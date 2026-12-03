//! Command execution: dispatches parsed commands to the debugger engine.
//!
//! Each command variant is mapped to the appropriate engine or app-state
//! mutation. Messages and errors are reported through the output buffer.

use super::{
    Command, DeleteTarget, FocusTarget, InfoSubcommand, PrintTarget, RunTarget, UnwatchTarget,
};
use crate::app::{AppState, ExecState, PaneFocus};
use crate::engine::breakpoint::InstrClass;
use crate::engine::condition::Condition;
use crate::engine::watchpoint::Watchpoint;
use crate::engine::{format_bytes, BackendInfo};
use crate::format::quantum::{
    coherence_summary, extract_top_k, format_basis_ket, format_coherence, format_quantum_header,
};
use crate::format::register::{format_complex, format_float, format_hybrid, format_int};
use cqam_core::instruction::Instruction;
use cqam_sim::noise::profile::{density_matrix_bytes, BUILTIN_PROFILES};
use cqam_sim::noise::NoiseMethod;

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
        Command::BreakAddr(addr, cond_str) => exec_break_addr(app, *addr, cond_str.as_deref()),
        Command::BreakLabel(label, cond_str) => {
            exec_break_label(app, label, cond_str.as_deref())
        }
        Command::BreakLine(line, cond_str) => exec_break_line(app, *line, cond_str.as_deref()),
        Command::BreakClass(class_name) => exec_break_class(app, class_name),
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
            if app.engine.sim_config.force_density_matrix == *density_matrix {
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
            let seed = seed.unwrap_or_else(crate::engine::random_seed);
            app.engine.set_seed(seed);
            apply_backend_change(app)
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
    app.do_restart()
        .map_err(|e| format!("{}; the new backend applies at the next restart", e))
}

fn exec_next(app: &mut AppState) {
    let current_depth = app.engine.ctx.call_stack.len();
    let is_call = matches!(
        app.engine.ctx.program.get(app.engine.ctx.pc),
        Some(Instruction::Call { .. })
    );

    if app.step_and_report() || !is_call {
        return;
    }
    // Stepped into the call: run until it returns.
    while app.engine.ctx.call_stack.len() > current_depth {
        if app.step_and_report() {
            return;
        }
    }
}

fn exec_run_to(app: &mut AppState, target: &RunTarget) -> Result<(), String> {
    if is_terminated(&app.execution_state) {
        return Err("Program has terminated. Use 'restart' to reset.".into());
    }

    let target_pc = match target {
        RunTarget::Addr(addr) => *addr,
        RunTarget::Label(label) => match app.engine.ctx.labels.get(label) {
            Some(&addr) => addr,
            None => return Err(format!("Label '{}' not found", label)),
        },
    };

    if target_pc >= app.engine.ctx.program.len() {
        return Err(format!(
            "Address 0x{:04X} is beyond program length ({})",
            target_pc,
            app.engine.ctx.program.len()
        ));
    }

    // Run until execution reaches the target, which may lie behind the PC
    // (e.g. the top of a loop). Always execute at least one instruction, so
    // `run to` the current PC means "until it comes round again".
    loop {
        if app.step_and_report() {
            return Ok(());
        }
        if app.engine.ctx.pc == target_pc {
            app.add_diagnostic(format!("Reached target PC 0x{:04X}", target_pc));
            app.execution_state = ExecState::Stopped;
            return Ok(());
        }
    }
}

fn exec_finish(app: &mut AppState) -> Result<(), String> {
    if is_terminated(&app.execution_state) {
        return Err("Program has terminated. Use 'restart' to reset.".into());
    }

    let current_depth = app.engine.ctx.call_stack.len();
    if current_depth == 0 {
        return Err("Not inside a call frame. Use 'continue' instead.".into());
    }

    while app.engine.ctx.call_stack.len() >= current_depth {
        if app.step_and_report() {
            return Ok(());
        }
    }
    app.add_diagnostic(format!("Returned from call, PC=0x{:04X}", app.engine.ctx.pc));
    app.execution_state = ExecState::Stopped;
    Ok(())
}

fn exec_break_addr(app: &mut AppState, addr: usize, cond_str: Option<&str>) -> Result<(), String> {
    if addr >= app.engine.ctx.program.len() {
        return Err(format!(
            "Address 0x{:04X} is beyond program length ({})",
            addr, app.engine.ctx.program.len()
        ));
    }

    let id = if let Some(cond_s) = cond_str {
        let cond = Condition::parse(cond_s).map_err(|e| format!("Invalid condition: {}", e))?;
        app.engine.breakpoints.add_conditional(addr, cond)
    } else {
        app.engine.breakpoints.add_address(addr)
    };

    app.add_diagnostic(format!("Breakpoint {} set at 0x{:04X}", id, addr));
    Ok(())
}

fn exec_break_label(app: &mut AppState, label: &str, cond_str: Option<&str>) -> Result<(), String> {
    let addr = match app.engine.ctx.labels.get(label) {
        Some(&a) => a,
        None => return Err(format!("Label '{}' not found", label)),
    };

    let cond = cond_str
        .map(|c| Condition::parse(c).map_err(|e| format!("Invalid condition: {}", e)))
        .transpose()?;
    let id = app.engine.breakpoints.add_label(label.to_string(), addr, cond);

    app.add_diagnostic(format!("Breakpoint {} set at {} (0x{:04X})", id, label, addr));
    Ok(())
}

fn exec_break_line(app: &mut AppState, line: usize, cond_str: Option<&str>) -> Result<(), String> {
    let Some(&last_line) = app.engine.source_lines.last() else {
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
        app.add_diagnostic(format!("Breakpoint {} set at line {} (0x{:04X})", id, line, addr));
    } else {
        app.add_diagnostic(format!(
            "Breakpoint {} set at line {} (0x{:04X}); line {} has no code",
            id, actual_line, addr, line
        ));
    }
    Ok(())
}

fn exec_break_class(app: &mut AppState, class_name: &str) -> Result<(), String> {
    let class = InstrClass::from_name(class_name).ok_or_else(|| {
        format!(
            "Unknown instruction class '{}'. Available: quantum, hybrid, branch, memory, ecall, float, complex",
            class_name
        )
    })?;
    let id = app.engine.breakpoints.add_class(class);
    app.add_diagnostic(format!("Breakpoint {} set on class '{}'", id, class_name));
    Ok(())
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
        PrintTarget::Register(name) => format_register_value(&app.engine.ctx, name)?,
        PrintTarget::CmemAddr(addr) => {
            let val = app.engine.ctx.cmem.load(*addr);
            format!("CMEM[0x{:04X}] = {} (0x{:016X})", addr, val, val as u64)
        }
        PrintTarget::CmemRange(lo, hi) => {
            if lo > hi {
                return Err(format!("Invalid range: 0x{:04X}..0x{:04X}", lo, hi));
            }
            let mut lines = Vec::new();
            let end = (*hi).min(lo + 64);
            for addr in *lo..=end {
                let val = app.engine.ctx.cmem.load(addr);
                if val != 0 {
                    lines.push(format!("  [{:04X}] = {}", addr, val));
                }
            }
            if lines.is_empty() {
                format!("CMEM[0x{:04X}..0x{:04X}]: all zero", lo, hi)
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
        if idx >= 16 { return Err(format!("Register index out of range: {}", idx)); }
        let val = ctx.iregs.regs[idx];
        return Ok(format!("R{} = {} (0x{:016X})", idx, format_int(val), val as u64));
    }
    if let Some(rest) = upper.strip_prefix('F') {
        let idx: usize = rest.parse().map_err(|_| format!("Invalid register: {}", name))?;
        if idx >= 16 { return Err(format!("Register index out of range: {}", idx)); }
        return Ok(format!("F{} = {}", idx, format_float(ctx.fregs.regs[idx])));
    }
    if let Some(rest) = upper.strip_prefix('Z') {
        let idx: usize = rest.parse().map_err(|_| format!("Invalid register: {}", name))?;
        if idx >= 16 { return Err(format!("Register index out of range: {}", idx)); }
        let (re, im) = ctx.zregs.regs[idx];
        return Ok(format!("Z{} = {}", idx, format_complex(re, im)));
    }
    if let Some(rest) = upper.strip_prefix('H') {
        let idx: usize = rest.parse().map_err(|_| format!("Invalid register: {}", name))?;
        if idx >= 8 { return Err(format!("Register index out of range: {}", idx)); }
        return Ok(format!("H{} = {}", idx, format_hybrid(&ctx.hregs.regs[idx])));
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
                let descs: Vec<String> = app.engine.breakpoints.iter().map(|bp| bp.describe()).collect();
                for desc in descs {
                    app.add_diagnostic(format!("  {}", desc));
                }
            }
        }
        InfoSubcommand::Watchpoints => {
            let wp_msg = if app.engine.watchpoints.is_empty() {
                "No watchpoints set.".to_string()
            } else {
                let names: Vec<String> = app.engine.watchpoints.iter().map(|wp| wp.name()).collect();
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
        InfoSubcommand::Psw => {
            let psw_line = {
                let psw = &app.engine.ctx.psw;
                format!(
                    "PSW: ZF={} NF={} OF={} PF={} QF={} SF={} EF={} HF={}",
                    psw.zf as u8, psw.nf as u8, psw.of as u8, psw.pf as u8,
                    psw.qf as u8, psw.sf as u8, psw.ef as u8, psw.hf as u8,
                )
            };
            app.add_diagnostic(psw_line);
            let trap_line = {
                let psw = &app.engine.ctx.psw;
                format!(
                    "Traps: halt={} arith={} qerr={} sync={}",
                    psw.trap_halt as u8, psw.trap_arith as u8,
                    psw.int_quantum_err as u8, psw.int_sync_fail as u8,
                )
            };
            app.add_diagnostic(trap_line);
        }
        InfoSubcommand::Resources => {
            let res_line = {
                let rt = &app.engine.ctx.resource_tracker;
                format!(
                    "Resources: T={} S={} Sup={:.1} Ent={:.1} Int={:.1}",
                    rt.total_time, rt.total_space,
                    rt.total_superposition, rt.total_entanglement, rt.total_interference,
                )
            };
            app.add_diagnostic(res_line);
            let cyc = app.engine.cycle_count;
            app.add_diagnostic(format!("Cycles: {}", cyc));
        }
        InfoSubcommand::Stack => {
            let stack_lines: Vec<String> = {
                let stack = &app.engine.ctx.call_stack;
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
                let labels = &app.engine.ctx.labels;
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
                let path = app.engine.program_path.display().to_string();
                let count = app.engine.ctx.program.len();
                let pc = app.engine.ctx.pc;
                let nlabels = app.engine.ctx.labels.len();
                let cycles = app.engine.cycle_count;
                format!(
                    "Program: '{}', {} instructions, {} labels, PC=0x{:04X}, Cycles={}",
                    path, count, nlabels, pc, cycles,
                )
            };
            app.add_diagnostic(prog_line);
        }
    }
}

/// Describe a quantum register: representation, purity, and the most
/// probable basis states (same filter as the QUANTUM pane).
fn quantum_report(app: &AppState, qi: usize) -> Vec<String> {
    let Some(handle) = app.engine.ctx.qregs[qi] else {
        let note = if app.engine.ctx.psw.forked {
            " (inside HFORK..HMERGE the Q file is shared by the threads)"
        } else {
            ""
        };
        return vec![format!("Q{}: not allocated{}", qi, note)];
    };
    let backend = &app.engine.backend;
    let result = extract_top_k(backend, handle, app.display.topk, app.display.threshold);
    let mut lines = vec![format_quantum_header(&result, qi as u8)];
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
    if let Some(coherence) = coherence_summary(backend, handle) {
        lines.push(format!("  {}", format_coherence(&coherence)));
    }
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
        let ctx = &app.engine.ctx;
        if show_nonzero || filter == "R" {
            let mut parts = Vec::new();
            for i in 0..16 {
                let v = ctx.iregs.regs[i];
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
                let v = ctx.fregs.regs[i];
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
                let (re, im) = ctx.zregs.regs[i];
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
                parts.push(format!("H{}={}", i, format_hybrid(&ctx.hregs.regs[i])));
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
    // Breakpoints, watchpoints, and backend settings carry over.
    let unresolved = app.engine.load(parsed, std::path::PathBuf::from(path));
    app.execution_state = ExecState::Stopped;
    app.code_scroll = 0;
    app.add_diagnostic(format!("Loaded {} instructions from '{}'", count, path));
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
                "  run [to ADDR|LBL] Synonym for continue / run to target",
                "  finish            Run until current call returns",
                "  break ADDR [if C] Set breakpoint at address",
                "  break LABEL       Set breakpoint at label",
                "  break line N      Set breakpoint at source line N",
                "  break class NAME  Break on instruction class",
                "  delete N|all      Delete breakpoint(s)",
                "  enable/disable N  Enable/disable breakpoint",
                "  watch REG         Watch register for changes",
                "  unwatch REG|all   Remove watchpoint(s)",
                "  print REG|CMEM[]  Print register or memory value",
                "  info SUB          Show info (breakpoints, registers, psw, ...)",
                "  set KEY VAL       Set display option (threshold, topk, qreg)",
                "  set backend sv|dm Statevector or density-matrix registers",
                "  set noise P|none  Noise profile or .toml file (see info backend)",
                "  set noise-method M  auto, density-matrix, or trajectory",
                "  set seed N|random RNG seed for measurements and noise",
                "  focus PANE        Focus a pane (code/state/quantum/output)",
                "  load FILE         Load a new program",
                "  restart           Restart program",
                "  quit              Exit debugger",
                "  help [CMD]        Show help",
                "",
                "Backend changes restart the program.",
                "",
                "Keys: F5/c=continue F10/Space=step F9=breakpoint at PC Tab=focus",
                "      Ctrl+R=restart Ctrl+C=quit (or interrupt while running)",
                "Commands are case-insensitive. Unambiguous prefixes accepted.",
            ];
            for line in &lines {
                app.add_diagnostic(line.to_string());
            }
        }
        Some(cmd) => {
            let help_text = match cmd.to_lowercase().as_str() {
                "step" | "s" => "step [N]  Execute N instructions (default 1). Aliases: s",
                "next" | "n" => "next  Step over CALL. Aliases: n",
                "continue" | "c" => "continue  Run until breakpoint/halt. Aliases: c",
                "run" => "run  Synonym for continue.\nrun to ADDR|LABEL  Run until the PC reaches the target\n  (which may be behind the PC, e.g. a loop head).",
                "finish" | "fin" => "finish  Run until current call returns. Aliases: fin",
                "break" | "b" => "break ADDR [if COND]  Set breakpoint.\nbreak LABEL [if COND]  Breakpoint at label.\nbreak line N [if COND]  Breakpoint at source line N\n  (moves to the next line with code). Without source (.cqb),\n  N is the listing line shown in the CODE pane.\nbreak class NAME  Break on class. Aliases: b",
                "delete" | "del" => "delete N  Delete breakpoint.\ndelete all  Delete all. Aliases: del",
                "enable" => "enable N  Enable breakpoint N.",
                "disable" => "disable N  Disable breakpoint N.",
                "watch" => "watch REG  Watch register (R0-R15, F0-F15, Z0-Z15).",
                "unwatch" => "unwatch REG  Remove watchpoint.\nunwatch all  Remove all.",
                "print" | "p" => "print REG  Print register.\nprint CMEM[ADDR]  Print memory.\nprint CMEM[LO..HI]  Print range. Aliases: p",
                "info" | "i" => "info breakpoints|watchpoints|registers [R|F|Z|H|Q]|quantum [QN]|psw|resources|stack|labels|program|backend",
                "set" => "set threshold FLOAT|topk N|qreg QN\n\
                          set backend sv|dm  Statevector or density-matrix registers.\n\
                          set noise PROFILE|FILE.toml|none  Noise profile.\n\
                          set noise-method auto|density-matrix|trajectory\n\
                          set seed N|random  RNG seed (kept across restarts).\n\
                          Backend settings restart the program.",
                "backend" | "noise" => "info backend  Show representation, noise, and seed.\n\
                          set backend sv|dm, set noise P|none, set noise-method M, set seed N|random",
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

    /// Uses `#! qubits 16` and a `.data` section (banner strings at 500/1000).
    const EXAMPLE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../examples/basic/ghz_verify.cqam");

    fn assert_matches_file(app: &AppState) {
        let expected = cqam_as::loader::load_program(EXAMPLE).unwrap();
        assert_eq!(app.engine.ctx.config.default_qubits, 16, "qubits pragma applied");
        assert!(!expected.data_section.cells.is_empty());
        for (addr, &val) in expected.data_section.cells.iter().enumerate() {
            assert_eq!(app.engine.ctx.cmem.load(addr as u16), val, ".data at {}", addr);
        }
    }

    #[test]
    fn load_and_restart_apply_pragmas_and_data() {
        let empty = DebuggerEngine::new(Vec::new(), "none".into(), SimConfig::default()).unwrap();
        let mut app = AppState::new(empty);

        execute_command(&Command::Load(EXAMPLE.to_string()), &mut app).unwrap();
        assert_matches_file(&app);

        // Clobber memory, then restart: the .data section must come back.
        app.engine.ctx.cmem.store(1000, 0);
        execute_command(&Command::Restart, &mut app).unwrap();
        assert_matches_file(&app);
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
        let engine = DebuggerEngine::from_parsed(parsed, path.into(), SimConfig::default()).unwrap();
        AppState::new(engine)
    }

    const LOOP_SRC: &str = "ILDI R0, 3\nLABEL: loop\nIDEC R0, R0\nJIF R0, loop\nHALT\n";

    #[test]
    fn run_to_a_target_behind_the_pc() {
        let mut app = loaded_app("loop.cqam", LOOP_SRC);
        app.run_command("run to 3");
        assert_eq!(app.engine.ctx.pc, 3, "reached JIF");
        app.run_command("run to loop");
        assert_eq!(app.engine.ctx.pc, 1, "came back round to the loop head");
        assert!(matches!(app.execution_state, ExecState::Stopped));
        assert_eq!(app.engine.ctx.iregs.regs[0], 2);
    }

    #[test]
    fn continue_past_a_breakpoint() {
        let mut app = loaded_app("loop2.cqam", LOOP_SRC);
        app.run_command("break 2");
        app.run_command("step 10");
        assert_eq!(app.engine.ctx.pc, 2, "stopped at the breakpoint");
        app.run_command("step");
        assert_eq!(app.engine.ctx.pc, 3, "step moves past the breakpoint");
    }

    #[test]
    fn set_backend_and_noise_restart_with_new_settings() {
        let src = "#! qubits 2\nILDI R1, 1\nQPREP Q0, ZERO\nQHADM Q0, Q0, R1\nHALT\n";
        let mut app = loaded_app("bell.cqam", src);
        app.run_command("step 3");
        assert_eq!(app.engine.cycle_count, 3);

        app.run_command("set backend dm");
        assert_eq!(app.engine.cycle_count, 0, "restarted");
        assert!(app.engine.backend_info().density_matrix);

        app.run_command("set noise superconducting");
        app.run_command("step 3");
        let q0 = app.engine.ctx.qregs[0].unwrap();
        use cqam_core::quantum_backend::QuantumBackend;
        assert!(app.engine.backend.purity(q0).unwrap() < 1.0);

        let errors_before = app.output_buffer.len();
        app.run_command("set noise nonsense");
        let last = app.output_buffer.last().unwrap();
        assert!(app.output_buffer.len() > errors_before && last.text.contains("unknown noise model"));
        assert_eq!(app.engine.sim_config.noise_profile(), Some("superconducting"));

        app.run_command("info backend");
        let report: Vec<&str> = app.output_buffer.iter().map(|l| l.text.as_str()).collect();
        assert!(report.iter().any(|l| l.starts_with("Noise: superconducting")), "{:?}", report);

        app.run_command("set noise none");
        app.run_command("set backend sv");
        assert_eq!(app.engine.backend_info().short_label(), "SV");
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
