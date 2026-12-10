//! Command execution: dispatches parsed commands to the debugger engine.
//!
//! Each command variant is mapped to the appropriate engine or app-state
//! mutation. Messages and errors are reported through the output buffer.

use super::{
    Command, DeleteTarget, FocusTarget, InfoSubcommand, Location, PrintTarget, UnwatchTarget,
};
use crate::app::{AppState, Display, ExecState, PaneFocus, RunGoal};
use crate::engine::condition::Condition;
use crate::engine::watchpoint::Watchpoint;
use crate::engine::{Assignment, BackendInfo, TrapPolicy, format_bytes, worker_state_label};
use crate::format::listing::code_lines;
use crate::format::quantum::{format_basis_ket, format_coherence, format_quantum_header};
use crate::format::register::{format_complex, format_float, format_hybrid, format_int};
use cqam_core::complex::C64;
use cqam_core::instruction::InstrClass;
use cqam_core::instruction::Instruction;
use cqam_sim::noise::NoiseMethod;
use cqam_sim::noise::profile::{BUILTIN_PROFILES, density_matrix_bytes};
use cqam_vm::isr::MaskableTrap;
use cqam_vm::monitor::WorkerState;

/// Execute a parsed command, mutating the application state.
///
/// Returns Ok(()) on success, or Err(message) on failure.
pub fn execute_command(cmd: &Command, app: &mut AppState) -> Result<(), String> {
    match cmd {
        Command::Step(n) => {
            if is_terminated(&app.execution_state) {
                return Err("Program has terminated. Use 'restart' to reset.".into());
            }
            app.do_step_n(*n);
            Ok(())
        }
        Command::Next => {
            if is_terminated(&app.execution_state) {
                return Err("Program has terminated. Use 'restart' to reset.".into());
            }
            exec_next(app);
            Ok(())
        }
        Command::Continue | Command::Run => {
            if is_terminated(&app.execution_state) {
                return Err("Program has terminated. Use 'restart' to reset.".into());
            }
            app.do_continue();
            Ok(())
        }
        Command::RunTo(target) => exec_run_to(app, target),
        Command::Finish => exec_finish(app),
        Command::Thread(thread) => exec_thread(app, *thread),
        Command::BreakAddr(..)
        | Command::BreakLabel(..)
        | Command::BreakLine(..)
        | Command::BreakClass(_) => exec_break(app, cmd, false),
        Command::TBreak(inner) => exec_break(app, inner, true),
        Command::Delete(target) => exec_delete(app, target),
        Command::Enable(id) => {
            if app.engine.breakpoints.enable(*id) {
                app.add_diagnostic(format!("Breakpoint {} enabled", id));
                Ok(())
            } else {
                Err(format!("No breakpoint with ID {}", id))
            }
        }
        Command::Disable(id) => {
            if app.engine.breakpoints.disable(*id) {
                app.add_diagnostic(format!("Breakpoint {} disabled", id));
                Ok(())
            } else {
                Err(format!("No breakpoint with ID {}", id))
            }
        }
        Command::Watch(reg) => exec_watch(app, reg),
        Command::Unwatch(target) => exec_unwatch(app, target),
        Command::Print(target) => exec_print(app, target),
        Command::List(target) => exec_list(app, target.as_ref()),
        Command::Display(None) => {
            if app.displays.is_empty() {
                app.add_diagnostic("No displays: 'display REG|CMEM[..]|QN' adds one".into());
            }
            show_displays(app);
            Ok(())
        }
        Command::Display(Some((text, target))) => {
            let display =
                Display { id: app.next_display, text: text.clone(), target: target.clone() };
            show_display(app, &display)?;
            app.next_display += 1;
            app.displays.push(display);
            Ok(())
        }
        Command::Undisplay(DeleteTarget::All) => {
            app.add_diagnostic(format!("Deleted {} display(s)", app.displays.len()));
            app.displays.clear();
            Ok(())
        }
        Command::Undisplay(DeleteTarget::Id(id)) => {
            let before = app.displays.len();
            app.displays.retain(|d| d.id != *id);
            if app.displays.len() == before {
                return Err(format!("No display number {}", id));
            }
            app.add_diagnostic(format!("Display {} deleted", id));
            Ok(())
        }
        Command::Info(sub) => {
            exec_info(sub, app);
            Ok(())
        }
        Command::SetThreshold(val) => {
            app.display.threshold = *val;
            app.add_diagnostic(format!("Threshold set to {}", val));
            Ok(())
        }
        Command::SetTopK(val) => {
            app.display.topk = *val;
            app.add_diagnostic(format!("TopK set to {}", val));
            Ok(())
        }
        Command::SetQReg(idx) => {
            app.display.selected_qreg = *idx;
            app.add_diagnostic(format!("Selected Q register: Q{}", idx));
            Ok(())
        }
        Command::SetBackend(density_matrix) => {
            if app.engine.sim_config().force_density_matrix == *density_matrix {
                app.add_diagnostic(format!(
                    "Registers already use the {} backend",
                    if *density_matrix { "density-matrix" } else { "statevector" }
                ));
                return Ok(());
            }
            app.engine.set_density_matrix(*density_matrix);
            apply_backend_change(app)
        }
        Command::SetNoise(spec) => {
            app.engine.set_noise(spec.as_deref())?;
            apply_backend_change(app)
        }
        Command::SetNoiseMethod(method) => {
            app.engine.set_noise_method(*method);
            if app.engine.backend_info().noise.is_none() {
                app.add_diagnostic(
                    "Noise method saved; it takes effect once a noise profile is set".into(),
                );
                return Ok(());
            }
            apply_backend_change(app)
        }
        Command::SetSeed(seed) => {
            let seed = seed.unwrap_or_else(crate::simconfig::random_seed);
            app.engine.set_seed(seed);
            apply_backend_change(app)
        }
        Command::SetFidelityThreshold(threshold) => {
            let mid_run =
                app.engine.cycle_count() > 0 && app.engine.ctx().config.min_purity != *threshold;
            app.engine.set_fidelity_threshold(*threshold);
            app.add_diagnostic(format!(
                "fidelity_threshold set to {}{}",
                threshold,
                if *threshold == 0.0 { " (QuantumError check off)" } else { "" }
            ));
            if mid_run {
                app.add_error(
                    "Changed mid-run: this run now differs from cqam-run; restart to run with \
                     the new threshold from the start"
                        .into(),
                );
            }
            Ok(())
        }
        Command::SetVar(assignment) => {
            if is_terminated(&app.execution_state) {
                return Err("Program has terminated. Use 'restart' to reset.".into());
            }
            if app.engine.selected_thread() != 0 {
                return Err(format!(
                    "set var writes thread 0's state, but thread {} is selected: 'thread 0' \
                     selects it",
                    app.engine.selected_thread()
                ));
            }
            app.engine.assign(*assignment)?;
            let target = match *assignment {
                Assignment::Int(r, _) => PrintTarget::Register(format!("R{}", r)),
                Assignment::Float(r, _) => PrintTarget::Register(format!("F{}", r)),
                Assignment::Complex(r, _) => PrintTarget::Register(format!("Z{}", r)),
                Assignment::Cmem(addr, _) => PrintTarget::CmemAddr(addr),
            };
            exec_print(app, &target)?;
            if app.engine.divergence().assignments.len() == 1 {
                app.add_error(
                    "This run now differs from cqam-run, which cannot change a value; restart \
                     to run without it"
                        .into(),
                );
            }
            Ok(())
        }
        Command::SetMaxCycles(n) => {
            app.engine.set_max_cycles(*n);
            app.add_diagnostic(format!("max-cycles set to {}", n));
            Ok(())
        }
        Command::SetDmLimit(gib) => {
            app.engine.set_density_matrix_limit_gib(*gib);
            let limit = app.engine.backend_info().density_matrix_limit;
            app.add_diagnostic(format!(
                "Density-matrix limit: {}",
                limit.map_or("none".to_string(), format_bytes)
            ));
            if let Some(warning) = app.engine.density_matrix_warning() {
                app.add_error(warning);
            }
            Ok(())
        }
        Command::Trap(traps, policy) => {
            for trap in traps {
                app.engine.trap_policies.set(trap, *policy);
            }
            let names: Vec<&str> = traps.iter().map(|t| t.name()).collect();
            app.add_diagnostic(format!(
                "Unhandled {}: {}",
                names.join(", "),
                describe_policy(*policy)
            ));
            if let Some(pending) = app.engine.pending_trap().cloned()
                && traps.contains(&pending.trap)
            {
                app.add_diagnostic(format!(
                    "Paused at the {} trap: resuming will {}",
                    pending.trap,
                    if *policy == TrapPolicy::Ignore { "run past it" } else { "halt" }
                ));
            }
            Ok(())
        }
        Command::Focus(_) if app.line_mode => {
            Err("There are no panes in line mode: 'list', 'info registers' and \
                 'info quantum' show what they would"
                .into())
        }
        Command::Focus(target) => {
            app.focus = match target {
                FocusTarget::Code => PaneFocus::Code,
                FocusTarget::State => PaneFocus::State,
                FocusTarget::Quantum => PaneFocus::Quantum,
                FocusTarget::Output => PaneFocus::Output,
            };
            Ok(())
        }
        Command::Load(path) => exec_load(app, path),
        Command::Restart => exec_restart(app),
        Command::Quit => {
            app.should_quit = true;
            Ok(())
        }
        Command::Help(topic) => {
            exec_help(topic, app);
            Ok(())
        }
        Command::Empty => Ok(()),
    }
}

fn is_terminated(state: &ExecState) -> bool {
    matches!(state, ExecState::Halted | ExecState::Error(_))
}

/// Restart the program so changed backend settings take effect.
fn apply_backend_change(app: &mut AppState) -> Result<(), String> {
    let summary = app.engine.backend_info().summary();
    app.add_diagnostic(format!("Backend: {}", summary));
    app.do_restart().map_err(|e| format!("{}; the new backend applies at the next restart", e))
}

/// What a trap policy does, for messages.
fn describe_policy(policy: TrapPolicy) -> &'static str {
    match policy {
        TrapPolicy::Stop => "stop (pause where cqam-run halts; resuming halts)",
        TrapPolicy::Halt => "halt (as cqam-run)",
        TrapPolicy::Ignore => "ignore (run past it; the run then differs from cqam-run)",
    }
}

/// `thread N`: show thread N in the panes; `step` then steps it.
fn exec_thread(app: &mut AppState, thread: Option<u16>) -> Result<(), String> {
    if let Some(thread) = thread {
        app.engine.select_thread(thread)?;
        app.code_cursor = None;
    }
    let selected = app.engine.selected_thread();
    let line = match (selected, app.engine.worker_view()) {
        (0, _) => format!("Thread 0 (PC 0x{:04X})", app.engine.ctx().pc),
        (t, Some(view)) => format!(
            "Thread {} (PC 0x{:04X}, {}): 'step' steps it alone; 'thread 0' to go back",
            t,
            view.status.pc,
            worker_state_label(&view.status.state)
        ),
        (t, None) => format!("Thread {}", t),
    };
    app.add_diagnostic(line);
    Ok(())
}

/// Lines for `info threads`.
fn threads_report(app: &AppState) -> Vec<String> {
    let Some(threads) = app.engine.parallel_region() else {
        return vec!["One thread: no parallel region (HFORK..HMERGE) is running".to_string()];
    };
    let marker = |t: u16| if t == app.engine.selected_thread() { "*" } else { " " };
    let mut lines = vec![format!("{} threads between HFORK and HMERGE:", threads)];
    let waiting = app.waiting.as_deref().map(|w| format!(" ({})", w)).unwrap_or_default();
    lines.push(format!(
        "{} 0  PC 0x{:04X}  cycles {}  {}{}",
        marker(0),
        app.engine.ctx().pc,
        app.engine.cycle_count(),
        match app.execution_state {
            ExecState::Running => "running",
            _ => "stopped",
        },
        waiting
    ));
    for status in app.engine.worker_statuses() {
        let detail = match &status.state {
            WorkerState::Failed(e) => format!(": {}", e),
            _ => String::new(),
        };
        lines.push(format!(
            "{} {}  PC 0x{:04X}  cycles {}  {}{}",
            marker(status.thread_id),
            status.thread_id,
            status.pc,
            status.cycles,
            worker_state_label(&status.state),
            detail
        ));
    }
    lines.push("'thread N' shows a thread; 'step' then steps it alone".to_string());
    lines
}

/// The context of the selected thread, for commands that read registers.
fn view_ctx(app: &AppState) -> Result<&cqam_vm::context::ExecutionContext, String> {
    app.engine.view_ctx().ok_or_else(|| {
        format!(
            "Thread {} is running; its registers can be read when it stops",
            app.engine.selected_thread()
        )
    })
}

/// Step over a CALL: run until the call returns (interruptible).
fn exec_next(app: &mut AppState) {
    if !app.thread0_selected("'next'") {
        return;
    }
    let is_call =
        matches!(app.engine.ctx().program.get(app.engine.ctx().pc), Some(Instruction::Call { .. }));
    if is_call {
        let depth = app.engine.ctx().call_stack.len();
        app.start_run(RunGoal::CallDepth { depth, finish: false });
    } else {
        app.do_step();
    }
}

/// The address `location` names in the loaded program.
fn resolve_location(app: &AppState, location: &Location) -> Result<usize, String> {
    let addr = match location {
        Location::Addr(addr) => *addr,
        Location::Label(label) => match app.engine.ctx().labels.get(label) {
            Some(&addr) => addr,
            None => return Err(format!("Label '{}' not found", label)),
        },
        Location::Line(line) => match app.engine.resolve_line(*line) {
            Some((addr, _)) => addr,
            None => return Err(format!("No code at or after line {}", line)),
        },
    };
    let len = app.engine.ctx().program.len();
    if addr >= len {
        return Err(format!("Address 0x{:04X} is beyond program length ({})", addr, len));
    }
    Ok(addr)
}

/// Instructions `list` shows, and how many of them come before its
/// location.
const LIST_LINES: usize = 10;
const LIST_BEFORE: usize = 4;

/// `list [LOC]`: the code around LOC or the PC of the shown thread, the PC
/// marked `=>` and breakpoints `b` (`d` disabled). A second `list` with
/// nothing done in between goes on where the first stopped.
fn exec_list(app: &mut AppState, target: Option<&Location>) -> Result<(), String> {
    let key = (app.engine.state_version(), app.engine.selected_thread());
    let start = match (target, app.list_next) {
        (Some(location), _) => resolve_location(app, location)?.saturating_sub(LIST_BEFORE),
        (None, Some((next, version, thread))) if (version, thread) == key => next,
        (None, _) => app.engine.view_pc().saturating_sub(LIST_BEFORE),
    };
    let len = app.engine.ctx().program.len();
    if start >= len {
        return Err(format!("The listing is at the end of the program ({} instructions)", len));
    }
    let end = (start + LIST_LINES).min(len);
    let pc = app.engine.view_pc();
    let breakpoints = &app.engine.breakpoints;
    let lines = code_lines(&app.engine, start..end, |addr| {
        let bp = match breakpoints.has_breakpoint_at(addr) {
            Some(bp) if bp.enabled => 'b',
            Some(_) => 'd',
            None => ' ',
        };
        format!("{}{}", bp, if addr == pc { "=>" } else { "  " })
    });
    for line in lines {
        app.add_diagnostic(line);
    }
    app.list_next = Some((end, key.0, key.1));
    Ok(())
}

fn exec_run_to(app: &mut AppState, target: &Location) -> Result<(), String> {
    if is_terminated(&app.execution_state) {
        return Err("Program has terminated. Use 'restart' to reset.".into());
    }
    let target_pc = resolve_location(app, target)?;

    // Run until execution reaches the target, which may lie behind the PC
    // (e.g. the top of a loop). At least one instruction runs, so `run to`
    // the current PC means "until it comes round again".
    app.start_run(RunGoal::Pc(target_pc));
    Ok(())
}

fn exec_finish(app: &mut AppState) -> Result<(), String> {
    if is_terminated(&app.execution_state) {
        return Err("Program has terminated. Use 'restart' to reset.".into());
    }

    let current_depth = app.engine.ctx().call_stack.len();
    if current_depth == 0 {
        return Err("Not inside a call frame. Use 'continue' instead.".into());
    }

    app.start_run(RunGoal::CallDepth { depth: current_depth - 1, finish: true });
    Ok(())
}

fn exec_break_addr(
    app: &mut AppState,
    addr: usize,
    cond_str: Option<&str>,
    temporary: bool,
) -> Result<(), String> {
    if addr >= app.engine.ctx().program.len() {
        return Err(format!(
            "Address 0x{:04X} is beyond program length ({})",
            addr,
            app.engine.ctx().program.len()
        ));
    }

    let id = if let Some(cond_s) = cond_str {
        let cond = Condition::parse(cond_s).map_err(|e| format!("Invalid condition: {}", e))?;
        app.engine.breakpoints.add_conditional(addr, cond)
    } else {
        app.engine.breakpoints.add_address(addr)
    };

    announce(app, id, temporary, format!("at 0x{:04X}", addr));
    Ok(())
}

fn exec_break_label(
    app: &mut AppState,
    label: &str,
    cond_str: Option<&str>,
    temporary: bool,
) -> Result<(), String> {
    let addr = match app.engine.ctx().labels.get(label) {
        Some(&a) => a,
        None => return Err(format!("Label '{}' not found", label)),
    };

    let cond = cond_str
        .map(|c| Condition::parse(c).map_err(|e| format!("Invalid condition: {}", e)))
        .transpose()?;
    let id = app.engine.breakpoints.add_label(label.to_string(), addr, cond);

    announce(app, id, temporary, format!("at {} (0x{:04X})", label, addr));
    Ok(())
}

fn exec_break_line(
    app: &mut AppState,
    line: usize,
    cond_str: Option<&str>,
    temporary: bool,
) -> Result<(), String> {
    let Some(&last_line) = app.engine.source_lines().last() else {
        return Err("Program has no instructions".into());
    };
    let (addr, actual_line) = app.engine.resolve_line(line).ok_or_else(|| {
        format!("Line {} is past the last line of code (line {})", line, last_line)
    })?;

    let cond = cond_str
        .map(|c| Condition::parse(c).map_err(|e| format!("Invalid condition: {}", e)))
        .transpose()?;
    let id = app.engine.breakpoints.add_line(actual_line, addr, cond);

    if actual_line == line {
        announce(app, id, temporary, format!("at line {} (0x{:04X})", line, addr));
    } else {
        let at = format!("at line {} (0x{:04X}); line {} has no code", actual_line, addr, line);
        announce(app, id, temporary, at);
    }
    Ok(())
}

/// Every instruction class name, separated by commas.
fn class_names() -> String {
    InstrClass::ALL.map(InstrClass::name).join(", ")
}

fn exec_break_class(app: &mut AppState, class_name: &str, temporary: bool) -> Result<(), String> {
    let class = InstrClass::from_name(class_name).ok_or_else(|| {
        format!("Unknown instruction class '{}'. Available: {}", class_name, class_names())
    })?;
    let id = app.engine.breakpoints.add_class(class);
    announce(app, id, temporary, format!("on class '{}'", class_name));
    Ok(())
}

/// Say breakpoint `id` is set `where_`; a temporary one (`tbreak`) is
/// deleted when first hit.
fn announce(app: &mut AppState, id: usize, temporary: bool, where_: String) {
    if temporary {
        app.engine.breakpoints.set_temporary(id);
        app.add_diagnostic(format!("Temporary breakpoint {} set {}", id, where_));
    } else {
        app.add_diagnostic(format!("Breakpoint {} set {}", id, where_));
    }
}

/// `break` (or `tbreak`, `temporary`) in any of its forms.
fn exec_break(app: &mut AppState, cmd: &Command, temporary: bool) -> Result<(), String> {
    match cmd {
        Command::BreakAddr(addr, cond) => exec_break_addr(app, *addr, cond.as_deref(), temporary),
        Command::BreakLabel(label, cond) => {
            exec_break_label(app, label, cond.as_deref(), temporary)
        }
        Command::BreakLine(line, cond) => exec_break_line(app, *line, cond.as_deref(), temporary),
        Command::BreakClass(class_name) => exec_break_class(app, class_name, temporary),
        other => Err(format!("Not a breakpoint: {:?}", other)),
    }
}

fn exec_delete(app: &mut AppState, target: &DeleteTarget) -> Result<(), String> {
    match target {
        DeleteTarget::Id(id) => {
            if app.engine.breakpoints.remove(*id) {
                app.add_diagnostic(format!("Breakpoint {} deleted", id));
                Ok(())
            } else {
                Err(format!("No breakpoint with ID {}", id))
            }
        }
        DeleteTarget::All => {
            let count = app.engine.breakpoints.len();
            app.engine.breakpoints.remove_all();
            app.add_diagnostic(format!("Deleted {} breakpoint(s)", count));
            Ok(())
        }
    }
}

fn exec_watch(app: &mut AppState, reg_name: &str) -> Result<(), String> {
    let wp = Watchpoint::parse(reg_name).ok_or_else(|| {
        format!("Invalid register '{}'. Expected R0-R15, F0-F15, or Z0-Z15", reg_name)
    })?;
    let name = wp.name();
    if app.engine.watchpoints.add(wp) {
        app.add_diagnostic(format!("Watchpoint set on {}", name));
        Ok(())
    } else {
        Err(format!("Watchpoint on {} already exists", name))
    }
}

fn exec_unwatch(app: &mut AppState, target: &UnwatchTarget) -> Result<(), String> {
    match target {
        UnwatchTarget::Register(reg_name) => {
            if app.engine.watchpoints.remove(reg_name) {
                app.add_diagnostic(format!("Watchpoint on {} removed", reg_name));
                Ok(())
            } else {
                Err(format!("No watchpoint on {}", reg_name))
            }
        }
        UnwatchTarget::All => {
            let count = app.engine.watchpoints.len();
            app.engine.watchpoints.remove_all();
            app.add_diagnostic(format!("Removed {} watchpoint(s)", count));
            Ok(())
        }
    }
}

/// Print `display`, its number first: `1: R2 = 5 (0x...)`.
fn show_display(app: &mut AppState, display: &Display) -> Result<(), String> {
    let from = app.output_buffer.len();
    exec_print(app, &display.target)?;
    if let Some(first) = app.output_buffer.get_mut(from) {
        first.text = format!("{}: {}", display.id, first.text);
    }
    Ok(())
}

/// Print every `display` expression; one that cannot be printed now (a
/// worker's Q register while it runs) says why.
pub(crate) fn show_displays(app: &mut AppState) {
    for display in app.displays.clone() {
        if let Err(e) = show_display(app, &display) {
            app.add_error(format!("{}: {}: {}", display.id, display.text, e));
        }
    }
}

fn exec_print(app: &mut AppState, target: &PrintTarget) -> Result<(), String> {
    if let PrintTarget::Register(name) = target
        && let Some(idx) = name.strip_prefix('Q').and_then(|i| i.parse::<usize>().ok())
    {
        if idx >= 8 {
            return Err(format!("Register index out of range: {}", idx));
        }
        for line in quantum_report(app, idx) {
            app.add_diagnostic(line);
        }
        return Ok(());
    }
    let text = match target {
        PrintTarget::Register(name) => format_register_value(view_ctx(app)?, name)?,
        PrintTarget::CmemAddr(addr) => {
            let val = view_ctx(app)?.cmem.load(*addr);
            format!("CMEM[0x{:05X}] = {} (0x{:016X})", addr, val, val as u64)
        }
        PrintTarget::CmemRange(lo, hi) => {
            if lo > hi {
                return Err(format!("Invalid range: 0x{:05X}..0x{:05X}", lo, hi));
            }
            let mut lines = Vec::new();
            let end = (*hi).min(lo + 64);
            let ctx = view_ctx(app)?;
            for addr in *lo..=end {
                let val = ctx.cmem.load(addr);
                if val != 0 {
                    lines.push(format!("  [{:05X}] = {}", addr, val));
                }
            }
            if lines.is_empty() {
                format!("CMEM[0x{:05X}..0x{:05X}]: all zero", lo, hi)
            } else {
                format!("CMEM[0x{:04X}..0x{:04X}]:\n{}", lo, hi, lines.join("\n"))
            }
        }
    };
    app.add_diagnostic(text);
    Ok(())
}

fn format_register_value(
    ctx: &cqam_vm::context::ExecutionContext,
    name: &str,
) -> Result<String, String> {
    let upper = name.to_uppercase();
    if let Some(rest) = upper.strip_prefix('R') {
        let idx: usize = rest.parse().map_err(|_| format!("Invalid register: {}", name))?;
        if idx >= 16 {
            return Err(format!("Register index out of range: {}", idx));
        }
        let val = ctx.iregs.as_slice()[idx];
        return Ok(format!("R{} = {} (0x{:016X})", idx, format_int(val), val as u64));
    }
    if let Some(rest) = upper.strip_prefix('F') {
        let idx: usize = rest.parse().map_err(|_| format!("Invalid register: {}", name))?;
        if idx >= 16 {
            return Err(format!("Register index out of range: {}", idx));
        }
        return Ok(format!("F{} = {}", idx, format_float(ctx.fregs.as_slice()[idx])));
    }
    if let Some(rest) = upper.strip_prefix('Z') {
        let idx: usize = rest.parse().map_err(|_| format!("Invalid register: {}", name))?;
        if idx >= 16 {
            return Err(format!("Register index out of range: {}", idx));
        }
        let C64(re, im) = ctx.zregs.as_slice()[idx];
        return Ok(format!("Z{} = {}", idx, format_complex(re, im)));
    }
    if let Some(rest) = upper.strip_prefix('H') {
        let idx: usize = rest.parse().map_err(|_| format!("Invalid register: {}", name))?;
        if idx >= 8 {
            return Err(format!("Register index out of range: {}", idx));
        }
        return Ok(format!("H{} = {}", idx, format_hybrid(&ctx.hregs.as_slice()[idx])));
    }
    Err(format!("Unknown register name: {}", name))
}

fn exec_info(sub: &InfoSubcommand, app: &mut AppState) {
    match sub {
        InfoSubcommand::Breakpoints => {
            if app.engine.breakpoints.is_empty() {
                app.add_diagnostic("No breakpoints set.".to_string());
            } else {
                app.add_diagnostic(format!("{} breakpoint(s):", app.engine.breakpoints.len()));
                let descs: Vec<String> =
                    app.engine.breakpoints.iter().map(|bp| bp.describe()).collect();
                for desc in descs {
                    app.add_diagnostic(format!("  {}", desc));
                }
            }
        }
        InfoSubcommand::Watchpoints => {
            let wp_msg = if app.engine.watchpoints.is_empty() {
                "No watchpoints set.".to_string()
            } else {
                let names: Vec<String> =
                    app.engine.watchpoints.iter().map(|wp| wp.name()).collect();
                format!("Watchpoints: {}", names.join(", "))
            };
            app.add_diagnostic(wp_msg);
        }
        InfoSubcommand::Registers(file) => {
            info_registers(file, app);
        }
        InfoSubcommand::Quantum(idx) => {
            let qi = idx.unwrap_or(app.display.selected_qreg) as usize;
            if qi >= 8 {
                app.add_diagnostic(format!("Q register index {} out of range", qi));
                return;
            }
            for line in quantum_report(app, qi) {
                app.add_diagnostic(line);
            }
        }
        InfoSubcommand::Backend => {
            for line in backend_report(&app.engine.backend_info()) {
                app.add_diagnostic(line);
            }
        }
        InfoSubcommand::Traps => {
            for line in traps_report(app) {
                app.add_diagnostic(line);
            }
        }
        InfoSubcommand::Threads => {
            for line in threads_report(app) {
                app.add_diagnostic(line);
            }
        }
        InfoSubcommand::Status => {
            for line in status_report(app) {
                app.add_diagnostic(line);
            }
        }
        InfoSubcommand::Display => {
            if app.displays.is_empty() {
                app.add_diagnostic("No displays".into());
            } else {
                let lines: Vec<String> =
                    app.displays.iter().map(|d| format!("  {}: {}", d.id, d.text)).collect();
                app.add_diagnostic("Displayed after every stop:".into());
                for line in lines {
                    app.add_diagnostic(line);
                }
            }
        }
        InfoSubcommand::Psw => {
            let (psw_line, trap_line) = match view_ctx(app) {
                Ok(ctx) => {
                    let psw = &ctx.psw;
                    // Every flag, in flag ID order.
                    let flags: Vec<String> = (0..cqam_vm::psw::ProgramStateWord::FLAG_COUNT as u8)
                        .filter_map(|id| cqam_core::instruction::FlagId::try_from(id).ok())
                        .map(|flag| format!("{}={}", flag, psw.get_flag(u8::from(flag)) as u8))
                        .collect();
                    (
                        format!("PSW: {}", flags.join(" ")),
                        format!(
                            "Traps: halt={} arith={} qerr={} sync={}",
                            psw.trap_halt as u8,
                            psw.trap_arith as u8,
                            psw.int_quantum_err as u8,
                            psw.int_sync_fail as u8,
                        ),
                    )
                }
                Err(e) => return app.add_error(e),
            };
            app.add_diagnostic(psw_line);
            app.add_diagnostic(trap_line);
        }
        InfoSubcommand::Resources => {
            let res_line = {
                let rt = &app.engine.ctx().resource_tracker;
                format!(
                    "Resources: T={} S={} Sup={:.1} Ent={:.1} Int={:.1}",
                    rt.total_time,
                    rt.total_space,
                    rt.total_superposition,
                    rt.total_entanglement,
                    rt.total_interference,
                )
            };
            app.add_diagnostic(res_line);
            let cyc = app.engine.cycle_count();
            app.add_diagnostic(format!("Cycles: {}", cyc));
        }
        InfoSubcommand::Stack => {
            let stack_lines: Vec<String> = {
                let stack = match view_ctx(app) {
                    Ok(ctx) => &ctx.call_stack,
                    Err(e) => return app.add_error(e),
                };
                if stack.is_empty() {
                    vec!["Call stack: empty".to_string()]
                } else {
                    let mut lines = vec![format!("Call stack (depth {}):", stack.len())];
                    for (i, addr) in stack.iter().enumerate() {
                        lines.push(format!("  [{}] 0x{:04X}", i, addr));
                    }
                    lines
                }
            };
            for line in stack_lines {
                app.add_diagnostic(line);
            }
        }
        InfoSubcommand::Labels => {
            let label_lines: Vec<String> = {
                let labels = &app.engine.ctx().labels;
                if labels.is_empty() {
                    vec!["No labels in program.".to_string()]
                } else {
                    let mut sorted: Vec<(&String, &usize)> = labels.iter().collect();
                    sorted.sort_by_key(|(_, addr)| **addr);
                    let mut lines = vec![format!("{} label(s):", sorted.len())];
                    for (name, addr) in &sorted {
                        lines.push(format!("  0x{:04X}  {}", addr, name));
                    }
                    lines
                }
            };
            for line in label_lines {
                app.add_diagnostic(line);
            }
        }
        InfoSubcommand::Program => {
            let prog_line = {
                let path = app.engine.program_path().display().to_string();
                let count = app.engine.ctx().program.len();
                let pc = app.engine.ctx().pc;
                let nlabels = app.engine.ctx().labels.len();
                let cycles = app.engine.cycle_count();
                format!(
                    "Program: '{}', {} instructions, {} labels, PC=0x{:04X}, Cycles={}",
                    path, count, nlabels, pc, cycles,
                )
            };
            app.add_diagnostic(prog_line);
        }
    }
}

/// `info status`: what the status bar shows, a line a part: the state,
/// PC and cycle, the threads, a pending trap, the backend, breakpoints and
/// watchpoints, and how the run departs from cqam-run.
fn status_report(app: &AppState) -> Vec<String> {
    let engine = &app.engine;
    let state = match &app.execution_state {
        ExecState::Stopped => "Stopped".to_string(),
        ExecState::Running => "Running".to_string(),
        ExecState::Halted => match engine.ctx().exit_status {
            Some(status) => format!("Exited with status {}", status),
            None => "Halted".to_string(),
        },
        ExecState::Error(msg) => format!("Stopped by an error ({})", msg),
    };
    let mut lines =
        vec![format!("{} at PC 0x{:04X}, cycle {}", state, engine.view_pc(), engine.cycle_count())];
    if let Some(summary) = engine.threads_summary() {
        let shown = match engine.selected_thread() {
            0 => String::new(),
            thread => format!("; showing thread {}", thread),
        };
        lines.push(format!("Threads: {}{}", summary, shown));
    }
    if let Some(waiting) = &app.waiting {
        lines.push(format!("Thread 0 waits: {}", waiting));
    }
    if let Some(trap) = engine.pending_trap() {
        lines.push(format!("Paused at a {} trap (see info traps)", trap.trap));
    }
    lines.push(format!("Backend: {}", engine.backend_info().summary()));
    lines.push(format!(
        "Breakpoints: {} enabled; watchpoints: {}",
        engine.breakpoints.enabled_count(),
        engine.watchpoints.len()
    ));
    if engine.divergence().is_empty() {
        lines.push("This run matches cqam-run with the same settings".to_string());
    } else {
        lines.push("This run differs from cqam-run:".to_string());
        lines.extend(engine.divergence().describe().into_iter().map(|d| format!("  - {}", d)));
    }
    lines
}

/// Describe a quantum register: representation, purity, and the most
/// probable basis states (same filter as the QUANTUM pane).
fn quantum_report(app: &AppState, qi: usize) -> Vec<String> {
    let mut lines = Vec::new();
    let thread = app.engine.selected_thread();
    if let Some(threads) = app.engine.parallel_region() {
        lines.push(format!(
            "({} threads between HFORK and HMERGE: Q registers are thread-local; thread {}'s)",
            threads, thread
        ));
    }
    let Some(ctx) = app.engine.view_ctx() else {
        lines.push(format!("Thread {} is running", thread));
        return lines;
    };
    let Some(handle) = ctx.qregs[qi] else {
        lines.push(format!("Q{}: not allocated", qi));
        return lines;
    };
    let view = match app.quantum_view(handle) {
        Ok(view) => view,
        Err(e) => {
            lines.push(format!("Q{}: {}", qi, e));
            return lines;
        }
    };
    let result = view.result;
    lines.push(format_quantum_header(&result, qi as u8));
    for entry in &result.entries {
        lines.push(format!(
            "  {}  p={:.4}",
            format_basis_ket(entry.basis_index, result.num_qubits),
            entry.probability
        ));
    }
    if result.suppressed_count > 0 {
        lines.push(format!(
            "  ({} states below threshold {})",
            result.suppressed_count, app.display.threshold
        ));
    }
    if let Some(coherence) = view.coherence {
        lines.push(format!("  {}", format_coherence(&coherence)));
    }
    lines
}

/// Lines for `info traps` (and `trap` without arguments).
fn traps_report(app: &AppState) -> Vec<String> {
    let engine = &app.engine;
    let mut lines = vec![format!(
        "Traps with no handler (SETIV) halt the program in cqam-run (exit status {}). \
         Here, for thread 0:",
        cqam_run::report::EXIT_UNHANDLED_TRAP
    )];
    for trap in MaskableTrap::ALL {
        lines.push(format!(
            "  {:<13} {}",
            trap.name(),
            describe_policy(engine.trap_policies.get(&trap))
        ));
    }
    lines.push("Worker threads always halt on them, as in cqam-run.".into());
    if !engine.ctx().config.enable_interrupts {
        lines.push(
            "Interrupts are disabled (enable_interrupts = false): traps are discarded.".into(),
        );
    }
    let threshold = engine.ctx().config.min_purity;
    lines.push(format!(
        "fidelity_threshold: {}{}, on the {} decoherence monitor",
        threshold,
        if threshold == 0.0 { " (QuantumError check off)" } else { "" },
        engine.ctx().config.monitor.name()
    ));
    if let Some(pending) = engine.pending_trap() {
        lines.push(format!(
            "Paused at an unhandled {} trap raised at PC 0x{:04X}",
            pending.trap, pending.pc
        ));
    }
    if engine.divergence().is_empty() {
        lines.push("This run matches cqam-run with the same settings.".into());
    } else {
        lines.push("This run differs from cqam-run:".into());
        lines.extend(engine.divergence().describe().into_iter().map(|l| format!("  - {}", l)));
    }
    lines.push(
        "Change with: trap quantum|arith|sync|all stop|halt|ignore, \
                set fidelity-threshold X"
            .into(),
    );
    lines
}

/// Format a duration in seconds with a readable unit.
fn format_seconds(t: f64) -> String {
    if t >= 1e-3 {
        format!("{:.3} ms", t * 1e3)
    } else if t >= 1e-6 {
        format!("{:.3} us", t * 1e6)
    } else {
        format!("{:.1} ns", t * 1e9)
    }
}

/// Lines for `info backend`.
fn backend_report(info: &BackendInfo) -> Vec<String> {
    let mut lines = Vec::new();
    let why = if info.forced_density_matrix {
        " (forced)"
    } else if info.density_matrix {
        " (required by the noise method)"
    } else {
        ""
    };
    let size = if info.density_matrix {
        format!(", {} per register", format_bytes(density_matrix_bytes(info.qubits)))
    } else {
        String::new()
    };
    lines.push(format!(
        "Representation: {}{}, {} qubits per QPREP{}",
        info.representation(),
        why,
        info.qubits,
        size
    ));
    match &info.noise {
        None => lines.push("Noise: none".to_string()),
        Some(n) => {
            let model = if n.profile == n.model {
                n.profile.clone()
            } else {
                format!("{} ({} model)", n.profile, n.model)
            };
            let method = if n.auto_method {
                format!("{} (auto for {} qubits)", n.method.name(), info.qubits)
            } else {
                n.method.name().to_string()
            };
            lines.push(format!("Noise: {}, method {}", model, method));
            lines.push(format!(
                "  gate times: 1q {}, 2q {}; readout noise: {}",
                format_seconds(n.single_gate_time),
                format_seconds(n.two_gate_time),
                if n.readout_noise { "yes" } else { "no" }
            ));
            if n.method == NoiseMethod::Trajectory {
                lines.push(
                    "  trajectory: each run samples one noisy path; the seed fixes which".into(),
                );
            }
        }
    }
    lines.push(format!(
        "fidelity_threshold: {}{}, on the {} decoherence monitor",
        info.fidelity_threshold,
        if info.fidelity_threshold == 0.0 { " (QuantumError check off)" } else { "" },
        info.monitor.name()
    ));
    lines.push(format!(
        "Density-matrix limit: {}",
        info.density_matrix_limit.map_or("none".to_string(), format_bytes)
    ));
    lines.push(format!("Seed: {} (restarts replay the same outcomes)", info.seed));
    lines.push(format!("Noise profiles: {}, or a .toml file", BUILTIN_PROFILES.join(", ")));
    lines.push(
        "Change with: set backend sv|dm, set noise P|none, set noise-method M, set seed N".into(),
    );
    lines
}

fn info_registers(file: &Option<String>, app: &mut AppState) {
    let show_nonzero = file.is_none();
    let filter = file.as_ref().map(|s| s.to_uppercase()).unwrap_or_default();

    // Collect all output lines first to avoid borrow conflicts.
    let mut lines: Vec<String> = Vec::new();
    {
        let ctx = match view_ctx(app) {
            Ok(ctx) => ctx,
            Err(e) => return app.add_error(e),
        };
        if show_nonzero || filter == "R" {
            let mut parts = Vec::new();
            for i in 0..16 {
                let v = ctx.iregs.as_slice()[i];
                if !show_nonzero || v != 0 {
                    parts.push(format!("R{}={}", i, format_int(v)));
                }
            }
            if parts.is_empty() && show_nonzero {
                lines.push("R-file: (all zero)".to_string());
            } else if !parts.is_empty() {
                lines.push(format!("R-file: {}", parts.join("  ")));
            }
        }
        if show_nonzero || filter == "F" {
            let mut parts = Vec::new();
            for i in 0..16 {
                let v = ctx.fregs.as_slice()[i];
                if !show_nonzero || v != 0.0 {
                    parts.push(format!("F{}={}", i, format_float(v)));
                }
            }
            if parts.is_empty() && show_nonzero {
                lines.push("F-file: (all zero)".to_string());
            } else if !parts.is_empty() {
                lines.push(format!("F-file: {}", parts.join("  ")));
            }
        }
        if show_nonzero || filter == "Z" {
            let mut parts = Vec::new();
            for i in 0..16 {
                let C64(re, im) = ctx.zregs.as_slice()[i];
                if !show_nonzero || re != 0.0 || im != 0.0 {
                    parts.push(format!("Z{}={}", i, format_complex(re, im)));
                }
            }
            if parts.is_empty() && show_nonzero {
                lines.push("Z-file: (all zero)".to_string());
            } else if !parts.is_empty() {
                lines.push(format!("Z-file: {}", parts.join("  ")));
            }
        }
        if show_nonzero || filter == "H" {
            let mut parts = Vec::new();
            for i in 0..8 {
                parts.push(format!("H{}={}", i, format_hybrid(&ctx.hregs.as_slice()[i])));
            }
            lines.push(format!("H-file: {}", parts.join("  ")));
        }
        if show_nonzero || filter == "Q" {
            let mut parts = Vec::new();
            for i in 0..8 {
                let desc = match &ctx.qregs[i] {
                    Some(_) => format!("Q{}=active", i),
                    None => format!("Q{}=---", i),
                };
                parts.push(desc);
            }
            lines.push(format!("Q-file: {}", parts.join("  ")));
        }
    }
    for line in lines {
        app.add_diagnostic(line);
    }
}

fn exec_load(app: &mut AppState, path: &str) -> Result<(), String> {
    let parsed = cqam_as::loader::load_program(path)
        .map_err(|e| format!("Failed to load '{}': {}", path, e))?;
    let count = parsed.instructions.len();
    let warnings = parsed.warnings.clone();
    // Breakpoints, watchpoints, and backend settings carry over.
    let unresolved = app.engine.load(parsed, std::path::PathBuf::from(path));
    app.execution_state = ExecState::Stopped;
    app.code_scroll = 0;
    app.add_diagnostic(format!("Loaded {} instructions from '{}'", count, path));
    app.report_parse_warnings(&warnings);
    app.note_synthetic_lines();
    app.report_unresolved_breakpoints(&unresolved);
    app.report_backend();
    Ok(())
}

fn exec_restart(app: &mut AppState) -> Result<(), String> {
    app.do_restart()
}

fn exec_help(topic: &Option<String>, app: &mut AppState) {
    match topic.as_deref() {
        None => {
            let lines = [
                "Commands:",
                "  step [N]          Step N instructions (default 1)",
                "  next              Step over CALL (execute until return)",
                "  continue          Run until breakpoint or halt",
                "  run [to LOC]      Synonym for continue / run to an address, label or line N",
                "  finish            Run until current call returns",
                "  thread [N]        Show thread N (HFORK); step then steps it alone",
                "  break ADDR [if C] Set breakpoint at address",
                "  break LABEL       Set breakpoint at label",
                "  break line N      Set breakpoint at source line N",
                "  break class NAME  Break on instruction class",
                "  tbreak ...        A breakpoint (as break) deleted when first hit",
                "  delete N|all      Delete breakpoint(s)",
                "  enable/disable N  Enable/disable breakpoint",
                "  watch REG         Watch register for changes",
                "  unwatch REG|all   Remove watchpoint(s)",
                "  print REG|CMEM[]  Print register or memory value",
                "  list [LOC]        Show the code around the PC, an address, label or line N",
                "  display [EXPR]    Print EXPR (as print does) after every stop",
                "  undisplay N|all   Remove display(s); info display lists them",
                "  info SUB          Show info (breakpoints, registers, psw, ...)",
                "  set KEY VAL       Set display option (threshold, topk, qreg)",
                "  set backend sv|dm Statevector or density-matrix registers",
                "  set noise P|none  Noise profile or .toml file (see info backend)",
                "  set noise-method M  auto, density-matrix, or trajectory",
                "  set seed N|random RNG seed for measurements and noise",
                "  set fidelity-threshold X  Purity below which QuantumError fires (0 = off)",
                "  set max-cycles N  Cycle limit (raise it to go on after hitting it)",
                "  set dm-limit GiB  Largest density matrix allowed (0 = unlimited)",
                "  set var REG = VAL Write r/f/z register or CMEM[ADDR] (run then differs from cqam-run)",
                "  trap [KIND POLICY] Unhandled traps: stop (default), halt, or ignore",
                "  focus PANE        Focus a pane (code/state/quantum/output)",
                "  load FILE         Load a new program",
                "  restart           Restart program",
                "  quit              Exit debugger",
                "  help [CMD]        Show help",
                "",
                "gdb's names work too: si/stepi, ni/nexti, r, l, d, tb, bt/backtrace/where",
                "(info stack), until/advance LOC (run to LOC).",
                "",
                "Backend changes restart the program. Defaults match cqam-run; settings",
                "that make a run differ from it (trap ... ignore, set var) are flagged.",
                "",
            ];
            let keys: &[&str] = if app.line_mode {
                &[
                    "An empty line repeats step, next, finish, continue or list.",
                    "At a terminal, Up/Down recall earlier lines; Home/End, Ctrl+A/E/U/K/W edit.",
                    "Ctrl+C interrupts a run or discards a line; Ctrl+D or 'quit' ends the session.",
                ]
            } else {
                &[
                    "Keys: F5=continue F10/Space=step F9=breakpoint at cursor/PC",
                    "      F4=run to cursor Tab=focus (in CODE, Up/Down move the cursor, Esc=PC)",
                    "      Ctrl+R=restart Ctrl+C=quit (or interrupt while running)",
                ]
            };
            for line in lines
                .iter()
                .chain(keys)
                .chain(&["Commands are case-insensitive. Unambiguous prefixes accepted."])
            {
                if app.line_mode && line.starts_with("  focus ") {
                    continue;
                }
                app.add_diagnostic(line.to_string());
            }
        }
        Some(cmd) => {
            let help_text = match cmd.to_lowercase().as_str() {
                "step" | "s" | "si" | "stepi" => {
                    "step [N]  Execute N instructions (default 1). Aliases: s, si, stepi"
                }
                "next" | "n" | "ni" | "nexti" => "next  Step over CALL. Aliases: n, ni, nexti",
                "continue" | "c" => "continue  Run until breakpoint/halt. Aliases: c",
                "run" | "r" | "until" | "u" | "advance" => {
                    "run  Synonym for continue. Aliases: r\nrun to ADDR|LABEL|line N  Run until the PC reaches the target\n  (which may be behind the PC, e.g. a loop head).\n  Aliases: until, u, advance (gdb's)."
                }
                "finish" | "fin" => "finish  Run until current call returns. Aliases: fin",
                "break" | "b" => {
                    "break ADDR [if COND]  Set breakpoint.\nbreak LABEL [if COND]  Breakpoint at label.\nbreak line N [if COND]  Breakpoint at source line N\n  (moves to the next line with code). Without source (.cqb),\n  N is the listing line shown in the CODE pane.\nbreak class NAME  Break on class. Aliases: b"
                }
                "tbreak" | "tb" => {
                    "tbreak ADDR|LABEL|line N|class NAME [if COND]  A breakpoint, as\n\
                          break sets, deleted when first hit. Aliases: tb"
                }
                "delete" | "del" | "d" => {
                    "delete N  Delete breakpoint.\ndelete all  Delete all. Aliases: del, d"
                }
                "enable" => "enable N  Enable breakpoint N.",
                "disable" => "disable N  Disable breakpoint N.",
                "watch" => "watch REG  Watch register (R0-R15, F0-F15, Z0-Z15).",
                "unwatch" => "unwatch REG  Remove watchpoint.\nunwatch all  Remove all.",
                "print" | "p" => {
                    "print REG  Print register.\nprint CMEM[ADDR]  Print memory.\nprint CMEM[LO..HI]  Print range. Aliases: p"
                }
                "display" | "undisplay" => {
                    "display REG|CMEM[ADDR]|CMEM[LO..HI]|QN  Print it now and after\n\
                          every stop, numbered. display  Print them all now.\n\
                          undisplay N|all  Remove display(s). info display  List them."
                }
                "list" | "l" => {
                    "list  Show 10 instructions around the PC (=>), breakpoints\n\
                          marked b (d: disabled). Again: the next 10.\n\
                          list ADDR|LABEL|line N  Show the code around it."
                }
                "info" | "i" => {
                    "info breakpoints|watchpoints|registers [R|F|Z|H|Q]|quantum [QN]|psw|resources|stack|labels|program|backend|traps|threads|status|display"
                }
                "thread" => {
                    "thread N  Show thread N of the parallel region (HFORK..HMERGE)\n\
                          in the panes, and make 'step' step it alone (the others\n\
                          stay paused). 'thread' alone names the selected thread.\n\
                          info threads  Each thread's PC, cycles and state.\n\
                          When execution stops, every thread stops (a breakpoint in\n\
                          any thread stops all); 'continue' runs them all again.\n\
                          'next', 'finish' and 'run to' follow thread 0."
                }
                "trap" => {
                    "trap  Show what happens to traps with no handler (SETIV).\n\
                          trap quantum|arith|sync|all stop|halt|ignore\n\
                          stop: pause where cqam-run halts; resuming halts (default).\n\
                          halt: halt at once, as cqam-run.\n\
                          ignore: run past it; the run then differs from cqam-run\n\
                          (flagged in the status bar and summarized at the end)."
                }
                "set" => {
                    "set threshold FLOAT|topk N|qreg QN\n\
                          set backend sv|dm  Statevector or density-matrix registers.\n\
                          set noise PROFILE|FILE.toml|none  Noise profile.\n\
                          set noise-method auto|density-matrix|trajectory\n\
                          set seed N|random  RNG seed (kept across restarts).\n\
                          Backend settings restart the program.\n\
                          set fidelity-threshold X  QuantumError threshold (0 = off).\n\
                          set max-cycles N  Cycle limit.\n\
                          set dm-limit GiB  Largest density matrix (0 = unlimited).\n\
                          set var rN|fN|zN|cmem[ADDR] = VALUE  Write it (thread 0): an integer\n\
                          (or 0x hex) for r and cmem, a float for f, 0.5+0.25i for z. The\n\
                          run then differs from cqam-run."
                }
                "backend" | "noise" => {
                    "info backend  Show representation, noise, and seed.\n\
                          set backend sv|dm, set noise P|none, set noise-method M, set seed N|random"
                }
                "focus" => "focus code|state|quantum|output",
                "load" => "load FILE  Load .cqam or .cqb file.",
                "restart" => "restart  Reset VM, reload program.",
                "quit" | "q" | "exit" => "quit  Exit debugger. Aliases: q, exit",
                "help" | "h" => "help [COMMAND]  Show help. Aliases: h",
                _ => {
                    app.add_diagnostic(format!("No help for '{}'", cmd));
                    return;
                }
            };
            for line in help_text.lines() {
                app.add_diagnostic(line.to_string());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::DebuggerEngine;
    use crate::simconfig::SimConfig;

    /// A program with a qubits pragma and a `.data` section (a string at 1000).
    const PRAGMA_AND_DATA: &str = "#! qubits 6\n.data\n    .org 1000\nmsg:\n    .ascii \"ghz\\n\"\n\
                                   .code\n    qprep q0, ghzs\n    qobserve h0, q0\n    halt\n";

    fn assert_matches_file(app: &AppState, path: &str) {
        let expected = cqam_as::loader::load_program(path).unwrap();
        assert_eq!(app.engine.ctx().config.default_qubits, 6, "qubits pragma applied");
        assert!(!expected.data_section.cells.is_empty());
        for (addr, &val) in expected.data_section.cells.iter().enumerate() {
            assert_eq!(app.engine.ctx().cmem.load(addr as u32), val, ".data at {}", addr);
        }
    }

    #[test]
    fn load_and_restart_apply_pragmas_and_data() {
        let empty = DebuggerEngine::new(Vec::new(), "none".into(), SimConfig::default()).unwrap();
        let mut app = AppState::new(empty);

        let path = write_program("pragma_and_data.cqam", PRAGMA_AND_DATA);
        execute_command(&Command::Load(path.clone()), &mut app).unwrap();
        assert_matches_file(&app, &path);

        // Clobber memory, then restart: the .data section must come back.
        app.engine.ctx_mut().cmem.store(1000, 0);
        execute_command(&Command::Restart, &mut app).unwrap();
        assert_matches_file(&app, &path);
    }

    fn write_program(name: &str, src: &str) -> String {
        let dir = std::env::temp_dir().join(format!("cqam-dbg-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        std::fs::write(&path, src).unwrap();
        path.to_string_lossy().into_owned()
    }

    fn loaded_app(name: &str, src: &str) -> AppState {
        let path = write_program(name, src);
        let parsed = cqam_as::loader::load_program(&path).unwrap();
        let engine =
            DebuggerEngine::from_parsed(parsed, path.into(), SimConfig::default()).unwrap();
        AppState::new(engine)
    }

    const LOOP_SRC: &str = "ILDI R0, 3\nLABEL: loop\nIDEC R0, R0\nJIF R0, loop\nHALT\n";

    /// `load` and `restart` show the parser's warnings.
    #[test]
    fn load_and_restart_show_parse_warnings() {
        let path = write_program("self_swap.cqam", "qprep q0, zero\nqxch q0, q0\nhalt\n");
        let mut app = loaded_app("plain.cqam", "halt\n");
        let warning = "warning: line 2: qxch q0, q0 swaps a register with itself; it is a nop";
        let count = |app: &AppState| app.output_buffer.iter().filter(|l| l.text == warning).count();
        execute_command(&Command::Load(path), &mut app).unwrap();
        assert_eq!(count(&app), 1);
        execute_command(&Command::Restart, &mut app).unwrap();
        assert_eq!(count(&app), 2);
    }

    #[test]
    fn run_to_a_target_behind_the_pc() {
        let mut app = loaded_app("loop.cqam", LOOP_SRC);
        app.run_command("run to 3");
        assert_eq!(app.engine.ctx().pc, 3, "reached JIF");
        app.run_command("run to loop");
        assert_eq!(app.engine.ctx().pc, 1, "came back round to the loop head");
        assert!(matches!(app.execution_state, ExecState::Stopped));
        assert_eq!(app.engine.ctx().iregs.as_slice()[0], 2);
    }

    #[test]
    fn continue_past_a_breakpoint() {
        let mut app = loaded_app("loop2.cqam", LOOP_SRC);
        app.run_command("break 2");
        app.run_command("step 10");
        assert_eq!(app.engine.ctx().pc, 2, "stopped at the breakpoint");
        app.run_command("step");
        assert_eq!(app.engine.ctx().pc, 3, "step moves past the breakpoint");
    }

    #[test]
    fn set_backend_and_noise_restart_with_new_settings() {
        let src = "#! qubits 2\nILDI R1, 1\nQPREP Q0, ZERO\nQHADM Q0, Q0, R1\nHALT\n";
        let mut app = loaded_app("bell.cqam", src);
        app.run_command("step 3");
        assert_eq!(app.engine.cycle_count(), 3);

        app.run_command("set backend dm");
        assert_eq!(app.engine.cycle_count(), 0, "restarted");
        assert!(app.engine.backend_info().density_matrix);

        app.run_command("set noise superconducting");
        app.run_command("step 3");
        let q0 = app.engine.ctx().qregs[0].unwrap();
        use cqam_core::quantum_backend::QuantumBackend;
        assert!(app.engine.backend().purity(q0).unwrap() < 1.0);

        let errors_before = app.output_buffer.len();
        app.run_command("set noise nonsense");
        let last = app.output_buffer.last().unwrap();
        assert!(
            app.output_buffer.len() > errors_before && last.text.contains("unknown noise model")
        );
        assert_eq!(app.engine.sim_config().noise_profile(), Some("superconducting"));

        app.run_command("info backend");
        let report: Vec<&str> = app.output_buffer.iter().map(|l| l.text.as_str()).collect();
        assert!(report.iter().any(|l| l.starts_with("Noise: superconducting")), "{:?}", report);

        app.run_command("set noise none");
        app.run_command("set backend sv");
        assert_eq!(app.engine.backend_info().short_label(), "SV");
    }

    /// The output since `from`, one line per entry.
    fn output_since(app: &AppState, from: usize) -> String {
        let lines: Vec<&str> = app.output_buffer[from..].iter().map(|l| l.text.as_str()).collect();
        lines.join("\n")
    }

    /// Run `command` to its end: its output.
    fn run(app: &mut AppState, command: &str) -> String {
        let from = app.output_buffer.len();
        app.run_command(command);
        app.finish_run();
        output_since(app, from)
    }

    /// Three times round a loop, then a quantum preparation.
    const LABELLED_LOOP: &str =
        "ildi r0, 3\nloop:\nidec r0, r0\njif r0, loop\nqprep q0, zero\nhalt\n";

    #[test]
    fn breakpoints_by_label_line_and_class() {
        let mut app = loaded_app("labelled.cqam", LABELLED_LOOP);
        assert!(run(&mut app, "break loop").contains("Breakpoint 1 set at loop (0x0001)"));
        assert!(run(&mut app, "break line 3").contains("Breakpoint 2 set at line 3 (0x0002)"));
        assert!(run(&mut app, "break class quantum").contains("on class 'quantum'"));
        assert!(run(&mut app, "break class nosuch").contains("Unknown instruction class"));
        assert!(run(&mut app, "break nosuch").contains("Label 'nosuch' not found"));
        assert!(run(&mut app, "break 99").contains("beyond program length"));
        let info = run(&mut app, "info breakpoints");
        assert!(info.contains("loop") && info.contains("quantum"), "{}", info);

        run(&mut app, "continue");
        assert_eq!(app.engine.ctx().pc, 1, "stopped at the label");
        run(&mut app, "continue");
        assert_eq!(app.engine.ctx().pc, 2, "stopped at line 3");

        // Disabled breakpoints do not stop the run; the class one does.
        assert!(run(&mut app, "disable 1").contains("Breakpoint 1 disabled"));
        assert!(run(&mut app, "disable 2").contains("Breakpoint 2 disabled"));
        run(&mut app, "continue");
        assert_eq!(app.engine.ctx().pc, 4, "stopped at QPREP, a quantum instruction");
        assert!(run(&mut app, "enable 9").contains("No breakpoint with ID 9"));
        assert!(run(&mut app, "enable 1").contains("Breakpoint 1 enabled"));

        assert!(run(&mut app, "delete 1").contains("Breakpoint 1 deleted"));
        assert!(run(&mut app, "delete 1").contains("No breakpoint with ID 1"));
        assert!(run(&mut app, "delete all").contains("Deleted 2 breakpoint(s)"));
        run(&mut app, "continue");
        assert!(matches!(app.execution_state, ExecState::Halted));
        assert!(run(&mut app, "step").contains("Program has terminated"));
    }

    #[test]
    fn watchpoints_stop_when_their_register_changes() {
        let mut app = loaded_app("watched.cqam", LABELLED_LOOP);
        assert!(run(&mut app, "watch r0").contains("Watchpoint set on R0"));
        assert!(run(&mut app, "watch r0").contains("already exists"));
        assert!(run(&mut app, "watch x9").contains("Invalid register 'X9'"));
        assert!(run(&mut app, "info watchpoints").contains("R0"));

        let stop = run(&mut app, "continue");
        assert!(stop.contains("Watchpoint triggered: R0 changed"), "{}", stop);
        assert_eq!(app.engine.ctx().iregs.as_slice()[0], 3);
        run(&mut app, "continue");
        assert_eq!(app.engine.ctx().iregs.as_slice()[0], 2, "the loop's first decrement");

        assert!(run(&mut app, "unwatch r0").contains("Watchpoint on R0 removed"));
        assert!(run(&mut app, "unwatch r0").contains("No watchpoint on R0"));
        run(&mut app, "continue");
        assert!(matches!(app.execution_state, ExecState::Halted));
    }

    #[test]
    fn display_settings_shape_the_state_report() {
        let src = "#! qubits 2\nqprep q0, uniform\nhalt\n";
        let mut app = loaded_app("display.cqam", src);
        run(&mut app, "step");
        let probabilities = |report: &str| report.matches("p=0.2500").count();
        assert_eq!(probabilities(&run(&mut app, "print q0")), 4);

        assert!(run(&mut app, "set topk 2").contains("TopK set to 2"));
        assert_eq!(probabilities(&run(&mut app, "print q0")), 2);
        assert!(run(&mut app, "set threshold 0.3").contains("Threshold set to 0.3"));
        let report = run(&mut app, "print q0");
        assert_eq!(probabilities(&report), 0);
        assert!(report.contains("(4 states below threshold 0.3)"), "{}", report);

        assert!(run(&mut app, "set qreg q1").contains("Selected Q register: Q1"));
        assert_eq!(app.display.selected_qreg, 1);
        assert!(run(&mut app, "set qreg q9").contains("out of range"));
        assert!(run(&mut app, "set topk 0").contains("topk must be at least 1"));
    }

    #[test]
    fn session_settings() {
        let mut app = loaded_app("session.cqam", LABELLED_LOOP);
        run(&mut app, "step 2");
        let note = run(&mut app, "set noise-method trajectory");
        assert!(note.contains("takes effect once a noise profile is set"), "{}", note);
        assert_eq!(app.engine.cycle_count(), 2, "no restart without noise");

        assert!(run(&mut app, "set seed 5").contains("** Program restarted **"));
        assert_eq!(app.engine.cycle_count(), 0);

        // Mid-run, a new fidelity threshold makes the run differ from cqam-run.
        run(&mut app, "step");
        let changed = run(&mut app, "set fidelity-threshold 0");
        assert!(changed.contains("(QuantumError check off)"), "{}", changed);
        assert!(changed.contains("Changed mid-run"), "{}", changed);
        assert!(!app.engine.divergence().is_empty());

        assert!(run(&mut app, "set dm-limit 0").contains("Density-matrix limit: none"));

        assert!(run(&mut app, "set max-cycles 4").contains("max-cycles set to 4"));
        let stop = run(&mut app, "continue");
        assert!(stop.contains("Max cycle limit (4) reached"), "{}", stop);
        assert_eq!(app.engine.cycle_count(), 4);
    }

    #[test]
    fn next_and_finish_go_over_and_out_of_calls() {
        let src = "call sub\nhalt\nsub:\nildi r0, 7\nildi r1, 8\nret\n";
        let mut app = loaded_app("calls.cqam", src);
        assert!(run(&mut app, "finish").contains("Not inside a call frame"));
        run(&mut app, "next");
        assert_eq!(app.engine.ctx().pc, 1, "next ran the whole call");
        assert_eq!(app.engine.ctx().iregs.as_slice()[0], 7);

        run(&mut app, "restart");
        run(&mut app, "step 2");
        assert_eq!(app.engine.ctx().call_stack.len(), 1, "inside sub");
        let stack = run(&mut app, "info stack");
        assert!(stack.contains("0x0001"), "the return address: {}", stack);
        run(&mut app, "finish");
        assert_eq!(app.engine.ctx().pc, 1, "back after the call");
        assert_eq!(app.engine.ctx().iregs.as_slice()[1], 8);
    }

    #[test]
    fn info_reports_and_help() {
        let mut app = loaded_app("info.cqam", LABELLED_LOOP);
        run(&mut app, "step 2");
        let registers = run(&mut app, "info registers");
        assert!(registers.contains("R0"), "{}", registers);
        let labels = run(&mut app, "info labels");
        assert!(labels.contains("1 label(s):") && labels.contains("0x0001  loop"), "{}", labels);
        let program = run(&mut app, "info program");
        assert!(program.contains("6 instructions, 1 labels, PC=0x0002, Cycles=2"), "{}", program);
        assert!(run(&mut app, "info resources").lines().count() > 1);
        assert!(run(&mut app, "info traps").contains("Traps with no handler"));
        assert!(run(&mut app, "help").contains("set KEY VAL"));
        assert!(run(&mut app, "help set").contains("set threshold FLOAT|topk N|qreg QN"));
        assert!(!app.should_quit);
        run(&mut app, "quit");
        assert!(app.should_quit);
    }

    #[test]
    fn print_q_reports_the_state() {
        let src = "#! qubits 1\nQPREP Q0, UNIF\nHALT\n";
        let mut app = loaded_app("unif.cqam", src);
        app.run_command("step");
        app.run_command("print Q0");
        let text: Vec<&str> = app.output_buffer.iter().map(|l| l.text.as_str()).collect();
        assert!(text.iter().any(|l| l.contains("|0>") && l.contains("p=0.5000")), "{:?}", text);
    }
}
