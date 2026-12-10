//! Application state and top-level event loop for the debugger TUI.

use std::cell::{Cell, RefCell};
use std::io;
use std::sync::mpsc::{Receiver, RecvTimeoutError, TryRecvError};
use std::time::Duration;

use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::Terminal;
use ratatui::backend::Backend;

use crate::command::exec::execute_command;
use crate::command::parse::parse_command;
use crate::ecall::{OutputLine, OutputSource};
use crate::engine::{DebuggerEngine, StopReason, worker_state_label};
use crate::format::quantum::{CoherenceSummary, TopKResult, coherence_summary, extract_top_k};
use cqam_core::quantum_backend::QRegHandle;
use cqam_run::report::unhandled_trap_hint;
use cqam_vm::isr::UnhandledTrap;
use cqam_vm::monitor::WorkerState;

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

/// Where a run started by `continue`, `step N`, `next`, `finish` or
/// `run to` ends, unless a breakpoint, watchpoint, trap or halt stops it
/// first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunGoal {
    /// No goal: run until something stops it (`continue`).
    Unbounded,
    /// After this many more instructions (`step N`).
    Steps(usize),
    /// When the PC reaches this address (`run to`, F4). At least one
    /// instruction runs first.
    Pc(usize),
    /// When the call stack is back to `depth` frames: `next` over a CALL
    /// (the current depth) or `finish` (one less).
    CallDepth { depth: usize, finish: bool },
}

/// The QUANTUM pane's data for one register, computed once per machine
/// state: reading a large density matrix on every redraw is expensive.
#[derive(Debug, Clone)]
pub struct QuantumView {
    key: ViewKey,
    pub result: TopKResult,
    pub coherence: Option<CoherenceSummary>,
}

/// State version, register, top-K, threshold, thread, worker version.
type ViewKey = (u64, u64, usize, u64, u16, u64);

/// A worker thread's [`QuantumView`] data.
type ViewData = (TopKResult, Option<CoherenceSummary>);

/// A request for a worker thread's [`QuantumView`] data, which the worker
/// computes on its own thread (it holds its own backend).
struct ViewRequest {
    key: ViewKey,
    /// The worker's answer to come; `None` once the worker has dropped the
    /// request without answering (its region ended).
    answer: Option<Receiver<ViewData>>,
}

/// An expression `display` prints after every stop.
#[derive(Debug, Clone)]
pub struct Display {
    /// Its number, for `undisplay`.
    pub id: usize,
    /// As typed: `r2`, `cmem[100..104]`, `q0`.
    pub text: String,
    pub target: crate::command::PrintTarget,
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
        Self { topk: 16, threshold: 0.01, selected_qreg: 0 }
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
    /// Goal of the current run (meaningful while Running).
    pub run_goal: RunGoal,
    /// What thread 0 is waiting for (other threads at a barrier, or
    /// finishing for HMERGE), while a run waits for them.
    pub waiting: Option<String>,
    /// CODE pane cursor, moved with the arrow keys while CODE has focus.
    /// `None` follows the PC. F9 and F4 act on it.
    pub code_cursor: Option<usize>,
    /// What `display` prints after every stop, and the next one's number.
    pub displays: Vec<Display>,
    pub next_display: usize,
    /// Where a second `list` goes on: the next address, as of this state
    /// version and thread (a step or a thread change lists the PC again).
    pub list_next: Option<(usize, u64, u16)>,
    /// Line mode (`--no-tui`): no panes, and program output not ended by a
    /// newline is shown when execution stops.
    pub line_mode: bool,
    /// Largest useful STATE / QUANTUM scroll offsets, as of the last draw.
    pub state_scroll_max: Cell<usize>,
    pub quantum_scroll_max: Cell<usize>,
    /// Cached QUANTUM pane data (see [`QuantumView`]).
    quantum_view: RefCell<Option<QuantumView>>,
    /// The request to a worker for QUANTUM pane data, while it is out.
    view_request: RefCell<Option<ViewRequest>>,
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
            run_goal: RunGoal::Unbounded,
            waiting: None,
            code_cursor: None,
            displays: Vec::new(),
            next_display: 1,
            list_next: None,
            line_mode: false,
            state_scroll_max: Cell::new(0),
            quantum_scroll_max: Cell::new(0),
            quantum_view: RefCell::new(None),
            view_request: RefCell::new(None),
        }
    }

    /// The QUANTUM pane's data for `handle`, recomputed only when the
    /// machine state or the display settings changed. For commands: a
    /// worker thread's data is waited for, up to 2 s.
    ///
    /// For a worker thread (`thread N`) the state is read on the worker's
    /// own thread, which must be paused: each thread has its own backend.
    pub fn quantum_view(&self, handle: QRegHandle) -> Result<QuantumView, String> {
        self.quantum_view_waiting(handle, Some(Duration::from_secs(2)))
    }

    /// [`quantum_view`](Self::quantum_view) for drawing, which never
    /// waits: a worker thread is asked for its data, which the event loop
    /// collects ([`collect_quantum_answer`](Self::collect_quantum_answer)),
    /// and meanwhile the error says the pane is waiting for it.
    pub fn quantum_view_now(&self, handle: QRegHandle) -> Result<QuantumView, String> {
        self.quantum_view_waiting(handle, None)
    }

    /// [`quantum_view`](Self::quantum_view), waiting at most `wait` for a
    /// worker's answer; `None` only asks.
    fn quantum_view_waiting(
        &self,
        handle: QRegHandle,
        wait: Option<Duration>,
    ) -> Result<QuantumView, String> {
        let thread = self.engine.selected_thread();
        let key = (
            self.engine.state_version(),
            handle.0,
            self.display.topk,
            self.display.threshold.to_bits(),
            thread,
            self.engine.worker_view().map_or(0, |v| v.status.version),
        );
        if let Some(view) = self.quantum_view.borrow().as_ref().filter(|v| v.key == key) {
            return Ok(view.clone());
        }
        let (topk, threshold) = (self.display.topk, self.display.threshold);
        if thread == 0 {
            let backend = self.engine.backend();
            let view = QuantumView {
                key,
                result: extract_top_k(backend, handle, topk, threshold),
                coherence: coherence_summary(backend, handle),
            };
            *self.quantum_view.borrow_mut() = Some(view.clone());
            return Ok(view);
        }

        // A worker thread: ask it, unless it was asked for this view.
        let asked = self.view_request.borrow().as_ref().is_some_and(|r| r.key == key);
        if !asked {
            let (tx, rx) = std::sync::mpsc::channel();
            let sent = self.engine.inspect_worker(
                thread,
                Box::new(move |_, backend| {
                    let _ = tx.send((
                        extract_top_k(backend, handle, topk, threshold),
                        coherence_summary(backend, handle),
                    ));
                }),
            );
            if !sent {
                let state = self
                    .engine
                    .worker_view()
                    .map_or("not running".to_string(), |v| worker_state_label(&v.status.state));
                return Err(format!(
                    "thread {} is {}: its quantum state can be read while it is paused",
                    thread, state
                ));
            }
            *self.view_request.borrow_mut() = Some(ViewRequest { key, answer: Some(rx) });
        }
        if let Some(wait) = wait {
            self.collect_quantum_answer(wait);
        }
        if let Some(view) = self.quantum_view.borrow().as_ref().filter(|v| v.key == key) {
            return Ok(view.clone());
        }
        let dropped = self.view_request.borrow().as_ref().is_some_and(|r| r.answer.is_none());
        Err(if dropped {
            format!("thread {} did not answer", thread)
        } else {
            format!("waiting for thread {} to read its quantum state", thread)
        })
    }

    /// Take the answer to the request for a worker's QUANTUM pane data,
    /// waiting for it at most `wait`. Whether the request was settled
    /// since the last call (answered, or dropped by the worker), so that
    /// the pane must be drawn again.
    pub fn collect_quantum_answer(&self, wait: Duration) -> bool {
        let mut request = self.view_request.borrow_mut();
        let Some(req) = request.as_mut() else { return false };
        let Some(answer) = &req.answer else { return false };
        let received = if wait.is_zero() {
            answer.try_recv().map_err(|e| e == TryRecvError::Disconnected)
        } else {
            answer.recv_timeout(wait).map_err(|e| e == RecvTimeoutError::Disconnected)
        };
        match received {
            Ok((result, coherence)) => {
                *self.quantum_view.borrow_mut() =
                    Some(QuantumView { key: req.key, result, coherence });
                *request = None;
                true
            }
            Err(dropped) => {
                if dropped {
                    req.answer = None;
                }
                dropped
            }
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
    /// Show the parser's warnings about the loaded program.
    pub fn report_parse_warnings(&mut self, warnings: &[cqam_core::parser::ParseWarning]) {
        for warning in warnings {
            self.add_diagnostic(format!("warning: {}", warning));
        }
    }

    pub fn add_diagnostic(&mut self, text: String) {
        self.push_output(OutputLine {
            cycle: self.engine.cycle_count(),
            source: OutputSource::Debugger,
            text,
        });
    }

    /// Add an error message to the output buffer.
    pub fn add_error(&mut self, text: String) {
        self.push_output(OutputLine {
            cycle: self.engine.cycle_count(),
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

    /// Move program output into the output buffer, ending a line the
    /// program has not ended yet (line mode, when execution stops: a
    /// prompt the program printed would stay hidden).
    pub fn end_output_line(&mut self) {
        self.drain_ecall_output();
        if let Some(line) = self.engine.flush_output() {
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
            PaneFocus::Code => self.move_code_cursor(-(n as isize)),
            PaneFocus::State => {
                self.state_scroll =
                    self.state_scroll.min(self.state_scroll_max.get()).saturating_sub(n)
            }
            PaneFocus::Quantum => {
                self.quantum_scroll =
                    self.quantum_scroll.min(self.quantum_scroll_max.get()).saturating_sub(n)
            }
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
            PaneFocus::Code => self.move_code_cursor(n as isize),
            PaneFocus::State => {
                self.state_scroll = (self.state_scroll + n).min(self.state_scroll_max.get())
            }
            PaneFocus::Quantum => {
                self.quantum_scroll = (self.quantum_scroll + n).min(self.quantum_scroll_max.get())
            }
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

    /// Move the CODE cursor by `delta` lines, starting from the PC.
    fn move_code_cursor(&mut self, delta: isize) {
        let last = self.engine.ctx().program.len().saturating_sub(1);
        let from = self.code_cursor.unwrap_or(self.engine.view_pc()).min(last);
        self.code_cursor = Some(from.saturating_add_signed(delta).min(last));
    }

    /// Where F9 and F4 act: the CODE cursor, or the PC.
    pub fn code_target(&self) -> usize {
        self.code_cursor.unwrap_or(self.engine.view_pc())
    }

    /// Scroll the focused pane to its start (Home).
    fn scroll_home(&mut self) {
        match self.focus {
            PaneFocus::Code => self.code_cursor = Some(0),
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
                self.code_cursor = Some(self.engine.ctx().program.len().saturating_sub(1));
            }
            PaneFocus::State => self.state_scroll = self.state_scroll_max.get(),
            PaneFocus::Quantum => self.quantum_scroll = self.quantum_scroll_max.get(),
            PaneFocus::Output => self.output_scroll = 0,
            PaneFocus::Cmd => {}
        }
    }

    /// Execute one instruction and report why execution stopped, if it did.
    /// Returns `true` if execution stopped. Every way of running the program
    /// (step, continue, next, finish, run to) goes through here.
    pub fn step_and_report(&mut self) -> bool {
        let result = self.engine.step_one();
        self.drain_ecall_output();
        self.report_worker_traps();
        self.waiting = result.waiting;
        match result.stopped_reason {
            Some(reason) => {
                self.handle_stop_reason(reason);
                true
            }
            None => false,
        }
    }

    /// Execute a single step of the selected thread.
    pub fn do_step(&mut self) {
        self.do_step_n(1);
    }

    /// Execute N steps of the selected thread, stopping early on
    /// breakpoint/halt/error. Thread 0 steps alone: the other threads stay
    /// paused, unless it has to wait for them at a barrier or HMERGE.
    pub fn do_step_n(&mut self, n: usize) {
        match (n, self.engine.selected_thread()) {
            (0, _) => {}
            (n, 0) => self.start_run(RunGoal::Steps(n)),
            (n, thread) => self.step_worker(thread, n),
        }
    }

    /// Execute N instructions of one worker thread; the others stay put.
    pub fn step_worker(&mut self, thread: u16, n: usize) {
        self.code_cursor = None;
        let count = u32::try_from(n).unwrap_or(u32::MAX);
        let status = match self.engine.step_worker(thread, count) {
            Ok(status) => status,
            Err(e) => return self.add_error(e),
        };
        match &status.state {
            WorkerState::Paused => {}
            WorkerState::Running => self.add_diagnostic(format!(
                "Thread {} is still running (PC 0x{:04X}); it stops with the others",
                thread, status.pc
            )),
            WorkerState::AtBarrier(name) => self.add_diagnostic(format!(
                "Thread {} is waiting at {} for the other threads; 'continue' runs them",
                thread, name
            )),
            WorkerState::Finished => self
                .add_diagnostic(format!("Thread {} reached HMERGE and waits for thread 0", thread)),
            WorkerState::Halted => self.add_error(format!(
                "** Thread {} halted at PC 0x{:04X}; thread 0 reports it at HMERGE **",
                thread, status.pc
            )),
            WorkerState::Failed(e) => {
                self.add_error(format!("** Thread {} failed: {} **", thread, e))
            }
        }
    }

    /// `next`, `finish` and `run to` follow thread 0. With a worker
    /// selected they would be ambiguous: say so instead.
    pub fn thread0_selected(&mut self, what: &str) -> bool {
        let thread = self.engine.selected_thread();
        if thread != 0 {
            self.add_error(format!(
                "{} follows thread 0, but thread {} is selected: 'thread 0' selects it \
                 ('step' steps thread {}, 'continue' runs all threads)",
                what, thread, thread
            ));
        }
        thread == 0
    }

    /// Run until something stops execution (continue).
    pub fn do_continue(&mut self) {
        self.start_run(RunGoal::Unbounded);
    }

    /// Start running toward `goal`. The first batch runs at once, so short
    /// runs finish before this returns; longer ones go on in the event loop,
    /// which keeps the UI responsive and lets Ctrl+C interrupt them.
    pub fn start_run(&mut self, goal: RunGoal) {
        let what = match goal {
            RunGoal::Pc(_) => Some("'run to'"),
            RunGoal::CallDepth { finish: true, .. } => Some("'finish'"),
            RunGoal::CallDepth { finish: false, .. } => Some("'next'"),
            _ => None,
        };
        if let Some(what) = what
            && !self.thread0_selected(what)
        {
            return;
        }
        self.code_cursor = None;
        self.run_goal = goal;
        self.execution_state = ExecState::Running;
        self.run_batch();
    }

    /// Stop the current run (Ctrl+C while running).
    pub fn interrupt(&mut self) {
        if matches!(self.execution_state, ExecState::Running) {
            self.execution_state = ExecState::Stopped;
            if self.line_mode {
                self.end_output_line();
            }
            let waiting = self.waiting.take().map(|w| format!(": {}", w)).unwrap_or_default();
            self.add_diagnostic(format!(
                "** Interrupted at PC 0x{:04X}{} **",
                self.engine.ctx().pc,
                waiting
            ));
            self.run_stopped();
        }
    }

    /// All-stop: when execution stops, so do the other threads.
    fn run_stopped(&mut self) {
        self.engine.set_workers_running(false);
        self.engine.refresh_worker_view();
        // Line mode shows them after its location line.
        if !self.line_mode {
            self.show_displays();
        }
    }

    /// Print every `display` expression, while execution is stopped (not
    /// once the program has ended).
    pub fn show_displays(&mut self) {
        if matches!(self.execution_state, ExecState::Stopped) {
            crate::command::exec::show_displays(self);
        }
    }

    /// Run until the current run stops (for scripted use and tests; the
    /// event loop does this a batch at a time).
    pub fn finish_run(&mut self) {
        while matches!(self.execution_state, ExecState::Running) {
            self.tick();
        }
    }

    /// One turn of a run: the next batch, as the event loop does between
    /// key polls. Does nothing unless running.
    pub fn tick(&mut self) {
        if matches!(self.execution_state, ExecState::Running) {
            self.run_batch();
            if self.waiting.is_some() {
                // Thread 0 waits for the other threads: don't spin.
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }

    /// After one more instruction: has the run reached its goal? Reports
    /// the goals worth announcing.
    fn goal_reached(&mut self) -> bool {
        let pc = self.engine.ctx().pc;
        match &mut self.run_goal {
            RunGoal::Unbounded => false,
            RunGoal::Steps(remaining) => {
                *remaining = remaining.saturating_sub(1);
                *remaining == 0
            }
            RunGoal::Pc(target) => {
                let reached = pc == *target;
                if reached {
                    self.add_diagnostic(format!("Reached target PC 0x{:04X}", pc));
                }
                reached
            }
            RunGoal::CallDepth { depth, finish } => {
                let finish = *finish;
                let reached = self.engine.ctx().call_stack.len() <= *depth;
                if reached && finish {
                    self.add_diagnostic(format!("Returned from call, PC=0x{:04X}", pc));
                }
                reached
            }
        }
    }

    /// Report unhandled traps that halted worker threads (they arrive at
    /// HMERGE). Worker threads always halt on them, as in cqam-run.
    fn report_worker_traps(&mut self) {
        for trap in self.engine.take_worker_traps() {
            self.add_error(format!(
                "** Thread {} halted: {} **",
                trap.thread_id,
                describe_trap(&trap)
            ));
            self.add_trap_hint(&trap);
        }
    }

    fn add_trap_hint(&mut self, trap: &UnhandledTrap) {
        let config = &self.engine.ctx().config;
        let hint = unhandled_trap_hint(&trap.trap, config.min_purity, config.monitor);
        self.add_diagnostic(format!("   {}", hint));
    }

    /// When the program ends, say how this run differed from cqam-run.
    fn report_divergence(&mut self) {
        if self.engine.divergence().is_empty() {
            return;
        }
        self.add_error("This run differs from cqam-run with the same settings:".to_string());
        for line in self.engine.divergence().describe() {
            self.add_error(format!("  - {}", line));
        }
    }

    /// Breakpoint `id` was hit: how to name it. A temporary one is deleted.
    fn breakpoint_hit(&mut self, id: usize) -> String {
        if self.engine.breakpoints.get(id).is_some_and(|bp| bp.temporary) {
            self.engine.breakpoints.remove(id);
            format!("Temporary breakpoint {} (now deleted)", id)
        } else {
            format!("Breakpoint {}", id)
        }
    }

    /// Handle a stop reason from the engine.
    pub fn handle_stop_reason(&mut self, reason: StopReason) {
        if self.line_mode {
            self.end_output_line();
        }
        match reason {
            StopReason::Breakpoint(id) => {
                let pc = self.engine.ctx().pc;
                let what = self.breakpoint_hit(id);
                self.add_diagnostic(format!("** {} hit at PC 0x{:04X} **", what, pc));
                self.execution_state = ExecState::Stopped;
            }
            StopReason::WorkerBreakpoint { thread, pc, id } => {
                // As in gdb, the thread that stopped becomes the selected one.
                let _ = self.engine.select_thread(thread);
                let what = self.breakpoint_hit(id);
                self.add_diagnostic(format!(
                    "** {} hit by thread {} at PC 0x{:04X}; all threads stopped. \
                     Showing thread {} ('thread 0' to go back) **",
                    what, thread, pc, thread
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
                self.add_diagnostic(match self.engine.ctx().exit_status {
                    Some(status) => format!("** Program exited with status {} **", status),
                    None => "** Program halted **".to_string(),
                });
                self.execution_state = ExecState::Halted;
                self.report_divergence();
            }
            StopReason::TrapHalt(trap) => {
                self.add_error(format!(
                    "** Program halted: {} (cqam-run exits with status {}) **",
                    describe_trap(&trap),
                    cqam_run::report::EXIT_UNHANDLED_TRAP
                ));
                self.add_trap_hint(&trap);
                self.execution_state = ExecState::Halted;
                self.report_divergence();
            }
            StopReason::TrapStop(trap) => {
                self.add_error(format!(
                    "** Paused: {}; cqam-run halts here **",
                    describe_trap(&trap)
                ));
                self.add_trap_hint(&trap);
                self.add_diagnostic(format!(
                    "   Resuming halts, as cqam-run does. To run past it instead: \
                     'trap {} ignore' (the run then differs from cqam-run)",
                    trap_keyword(&trap)
                ));
                self.execution_state = ExecState::Stopped;
            }
            StopReason::Error(msg) => {
                self.add_error(format!("** Runtime error: {} **", msg));
                if msg.contains("reached the cycle limit") {
                    // A worker thread: it has left, so this run cannot go on.
                    self.add_diagnostic(
                        "   'set max-cycles N' raises the limit (worker threads get it at HFORK); \
                         'restart' to run again"
                            .to_string(),
                    );
                }
                self.execution_state = ExecState::Error(msg);
            }
            StopReason::EndOfProgram => {
                self.add_diagnostic("** Reached end of program **".to_string());
                self.execution_state = ExecState::Halted;
                self.report_divergence();
            }
            StopReason::MaxCycles => {
                self.add_diagnostic(format!(
                    "** Max cycle limit ({}) reached; cqam-run stops here. \
                     'set max-cycles N' raises it to go on **",
                    self.engine.max_cycles()
                ));
                self.execution_state = ExecState::Stopped;
            }
        }
    }

    /// Execute a batch of instructions toward the run's goal.
    ///
    /// All threads run during `continue`, `next`, `finish` and `run to`.
    /// Stepping thread 0 (`step`, `step N`) leaves the others paused, unless
    /// thread 0 has to wait for them (a barrier, HMERGE): then they run
    /// until it can go on. Waiting does not count as a step.
    fn run_batch(&mut self) {
        let all_threads = !matches!(self.run_goal, RunGoal::Steps(_));
        self.engine.set_workers_running(all_threads || self.waiting.is_some());
        for _ in 0..self.run_batch_size {
            let stopped = self.step_and_report();
            if !stopped && self.waiting.is_some() {
                // Back to the event loop: it polls keys, then retries.
                self.engine.set_workers_running(true);
                break;
            }
            if !all_threads && self.engine.workers_running() {
                self.engine.set_workers_running(false);
            }
            if stopped {
                break;
            }
            if self.goal_reached() {
                self.execution_state = ExecState::Stopped;
                break;
            }
        }
        if matches!(self.execution_state, ExecState::Running) {
            self.engine.refresh_worker_view();
        } else {
            self.waiting = None;
            self.run_stopped();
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
    /// pane. A run (`continue`, `step N`, ...) executes its first batch here;
    /// if it is still `Running` afterwards, the event loop (or
    /// [`AppState::finish_run`]) carries it on. `false` if the command
    /// failed (its error is in OUTPUT): a script stops there.
    pub fn run_command(&mut self, input: &str) -> bool {
        let result = parse_command(input).and_then(|cmd| execute_command(&cmd, self));
        if let Err(e) = &result {
            self.add_error(e.clone());
        }
        result.is_ok()
    }

    /// Toggle a breakpoint at the CODE cursor (or the PC).
    fn toggle_breakpoint_at_cursor(&mut self) {
        let pc = self.code_target();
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
                    self.engine.cycle_count()
                )));
            }

            if matches!(self.execution_state, ExecState::Running) {
                // Keys still work while running: Ctrl+C interrupts, and
                // typing, scrolling and F9 behave as usual.
                if event::poll(Duration::from_millis(1))?
                    && let Event::Key(key) = event::read()?
                    && key.kind == KeyEventKind::Press
                {
                    if key.code == KeyCode::Char('c')
                        && key.modifiers.contains(KeyModifiers::CONTROL)
                    {
                        self.interrupt();
                        dirty = true;
                        continue;
                    }
                    self.handle_key(key);
                }
                self.tick();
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
            } else if self.collect_quantum_answer(Duration::ZERO) {
                // A worker answered the QUANTUM pane's request.
                dirty = true;
            }
        }
    }

    /// Handle a key press. While a run is in progress, execution keys and
    /// commands wait (Ctrl+C interrupts); typing, scrolling and F9 work.
    pub fn handle_key(&mut self, key: KeyEvent) {
        if self.handle_global_key(&key) {
            return;
        }

        let can_run = matches!(self.execution_state, ExecState::Stopped);
        let running = matches!(self.execution_state, ExecState::Running);
        let line_empty = self.command_line.is_empty();

        match key.code {
            // Execution shortcuts (only while no command is being typed).
            KeyCode::F(5) if can_run && line_empty => self.do_continue(),
            KeyCode::F(10) | KeyCode::F(11) if can_run && line_empty => self.do_step(),
            KeyCode::F(9) if line_empty => self.toggle_breakpoint_at_cursor(),
            KeyCode::F(4) if can_run && line_empty => match self.code_cursor {
                Some(target) => self.start_run(RunGoal::Pc(target)),
                None => self.add_diagnostic(
                    "F4 runs to the CODE cursor: Tab to CODE and move it with Up/Down".into(),
                ),
            },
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
            // Esc in CODE first returns the cursor to the PC.
            KeyCode::Esc if self.focus == PaneFocus::Code && self.code_cursor.is_some() => {
                self.code_cursor = None
            }
            KeyCode::Esc => self.focus_cmd(),

            // Command input: typing from any pane goes to the command line.
            KeyCode::Char(c) => {
                self.command_line.push(c);
                self.focus = PaneFocus::Cmd;
            }
            KeyCode::Backspace => {
                self.command_line.pop();
            }
            KeyCode::Enter if running && !line_empty => self.add_diagnostic(
                "Running: press Ctrl+C to interrupt, then press Enter to run the command".into(),
            ),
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
        let path = self.engine.program_path().to_string_lossy().to_string();
        let parsed = cqam_as::loader::load_program(&path)
            .map_err(|e| format!("Failed to reload program: {}", e))?;
        let warnings = parsed.warnings.clone();
        let unresolved = self.engine.restart(parsed);
        self.execution_state = ExecState::Stopped;
        self.code_scroll = 0;
        self.code_cursor = None;
        self.add_diagnostic("** Program restarted **".to_string());
        self.report_parse_warnings(&warnings);
        self.report_unresolved_breakpoints(&unresolved);
        self.report_density_matrix_warning();
        Ok(())
    }

    /// Explain listing line numbers when the program has no source.
    pub fn note_synthetic_lines(&mut self) {
        if self.engine.synthetic_lines() {
            self.add_diagnostic(
                if self.line_mode {
                    "No source line info: using listing lines (line N = Nth listing entry)"
                } else {
                    "No source line info: using listing lines (line N = Nth entry in CODE pane)"
                }
                .to_string(),
            );
        }
    }

    /// Describe the quantum backend in the OUTPUT pane.
    pub fn report_backend(&mut self) {
        let summary = self.engine.backend_info().summary();
        self.add_diagnostic(format!("Backend: {}", summary));
        if let Some(note) = self.engine.shots_note() {
            self.add_diagnostic(note);
        }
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

/// e.g. "unhandled QuantumError trap at PC 0x0003".
fn describe_trap(trap: &UnhandledTrap) -> String {
    format!("unhandled {} trap at PC 0x{:04X}", trap.trap, trap.pc)
}

/// The `trap` command's keyword for a trap.
pub fn trap_keyword(trap: &UnhandledTrap) -> &'static str {
    match trap.trap {
        cqam_vm::isr::MaskableTrap::Arithmetic => "arith",
        cqam_vm::isr::MaskableTrap::QuantumError => "quantum",
        cqam_vm::isr::MaskableTrap::SyncFailure => "sync",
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
        assert_eq!(app.engine.ctx().pc, 1, "Space steps");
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
        assert_eq!(app.engine.ctx().pc, 0);
    }

    #[test]
    fn typing_from_another_pane_goes_to_the_command_line() {
        let mut app = app(vec![Instruction::Halt]);
        app.focus = PaneFocus::Code;
        press(&mut app, KeyCode::Char('s'));
        assert_eq!(app.command_line, "s");
        assert_eq!(app.focus, PaneFocus::Cmd);
    }

    fn ctrl(app: &mut AppState, c: char) {
        app.handle_key(KeyEvent::new(KeyCode::Char(c), KeyModifiers::CONTROL));
    }

    fn type_line(app: &mut AppState, text: &str) {
        for c in text.chars() {
            press(app, KeyCode::Char(c));
        }
        press(app, KeyCode::Enter);
    }

    /// An app on `src`, written to a file (restarts read it again).
    fn app_from_file(name: &str, src: &str) -> AppState {
        let dir = std::env::temp_dir().join(format!("cqam-dbg-app-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        std::fs::write(&path, src).unwrap();
        let parsed = cqam_as::loader::load_program(path.to_str().unwrap()).unwrap();
        AppState::new(DebuggerEngine::from_parsed(parsed, path, SimConfig::default()).unwrap())
    }

    const THREE_LOADS: &str = "ildi r0, 1\nildi r1, 2\nildi r2, 3\nhalt\n";

    #[test]
    fn enter_runs_the_command_line_and_up_down_walk_the_history() {
        let mut app = app_from_file("history.cqam", THREE_LOADS);
        type_line(&mut app, "step");
        assert_eq!(app.engine.ctx().pc, 1);
        assert!(app.command_line.is_empty());
        type_line(&mut app, "info psw");
        press(&mut app, KeyCode::Backspace);
        assert_eq!(app.command_history, ["step", "info psw"]);

        press(&mut app, KeyCode::Up);
        assert_eq!(app.command_line, "info psw");
        press(&mut app, KeyCode::Up);
        assert_eq!(app.command_line, "step");
        press(&mut app, KeyCode::Up);
        assert_eq!(app.command_line, "step", "the oldest stays");
        press(&mut app, KeyCode::Down);
        assert_eq!(app.command_line, "info psw");
        press(&mut app, KeyCode::Down);
        assert!(app.command_line.is_empty(), "past the newest: an empty line");

        type_line(&mut app, "stpe");
        assert!(matches!(app.output_buffer.last(), Some(l) if l.source == OutputSource::Error));
    }

    #[test]
    fn f9_and_f4_act_on_the_code_cursor() {
        let mut app = app_from_file("cursor.cqam", THREE_LOADS);
        press(&mut app, KeyCode::F(4));
        assert!(app.output_buffer.last().unwrap().text.starts_with("F4 runs to the CODE cursor"));
        press(&mut app, KeyCode::F(9));
        assert!(app.engine.breakpoints.has_breakpoint_at(0).is_some(), "at the PC");
        press(&mut app, KeyCode::F(9));
        assert!(app.engine.breakpoints.is_empty(), "F9 again removes it");

        press(&mut app, KeyCode::Tab);
        assert_eq!(app.focus, PaneFocus::Code);
        press(&mut app, KeyCode::Down);
        press(&mut app, KeyCode::Down);
        assert_eq!(app.code_cursor, Some(2));
        press(&mut app, KeyCode::F(9));
        assert!(app.engine.breakpoints.has_breakpoint_at(2).is_some(), "at the cursor");
        press(&mut app, KeyCode::F(9));
        press(&mut app, KeyCode::F(4));
        app.finish_run();
        assert_eq!(app.engine.ctx().pc, 2, "F4 ran to the cursor");

        // Esc first returns the cursor to the PC, then focus to CMD.
        press(&mut app, KeyCode::Down);
        press(&mut app, KeyCode::Esc);
        assert_eq!((app.code_cursor, app.focus), (None, PaneFocus::Code));
        press(&mut app, KeyCode::Esc);
        assert_eq!(app.focus, PaneFocus::Cmd);
    }

    #[test]
    fn tab_cycles_the_panes() {
        let mut app = app(vec![Instruction::Halt]);
        let mut seen = Vec::new();
        for _ in 0..5 {
            press(&mut app, KeyCode::Tab);
            seen.push(app.focus);
        }
        use PaneFocus::*;
        assert_eq!(seen, [Code, State, Quantum, Output, Code]);
        press(&mut app, KeyCode::BackTab);
        assert_eq!(app.focus, Output);
    }

    #[test]
    fn ctrl_r_restarts_and_ctrl_q_quits() {
        let mut app = app_from_file("restart.cqam", THREE_LOADS);
        type_line(&mut app, "step 2");
        assert_eq!(app.engine.ctx().pc, 2);
        ctrl(&mut app, 'r');
        assert_eq!(app.engine.ctx().pc, 0);
        assert!(app.output_buffer.iter().any(|l| l.text == "** Program restarted **"));
        assert!(!app.should_quit);
        ctrl(&mut app, 'q');
        assert!(app.should_quit);
    }

    #[test]
    fn a_command_waits_while_a_run_goes_on() {
        let mut app = app_from_file("spin.cqam", "spin:\njmp spin\n");
        app.start_run(RunGoal::Unbounded);
        type_line(&mut app, "info psw");
        assert_eq!(app.command_line, "info psw", "kept for after the run");
        assert!(app.output_buffer.last().unwrap().text.starts_with("Running: press Ctrl+C"));
        app.interrupt();
        assert!(matches!(app.execution_state, ExecState::Stopped));
        press(&mut app, KeyCode::Enter);
        assert!(app.command_line.is_empty(), "run once stopped");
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
