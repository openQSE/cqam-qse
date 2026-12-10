//! Debugger engine: owns the VM execution context and provides instrumented
//! single-step execution with breakpoint, watchpoint, and snapshot support.

pub mod breakpoint;
pub mod condition;
pub mod snapshot;
pub mod watchpoint;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use crate::ecall::{OutputCollector, OutputLine};
use crate::engine::breakpoint::BreakpointTable;
use crate::engine::snapshot::RegisterSnapshot;
use crate::engine::watchpoint::WatchpointTable;
use crate::simconfig::SimConfig;
use cqam_core::complex::C64;
use cqam_core::instruction::Instruction;
use cqam_core::parser::{DataSection, ParsedProgram, ProgramMetadata, SharedSection};
use cqam_run::runner::{build_context, configure_sim_backend};
use cqam_sim::backend::SimulationBackend;
use cqam_sim::noise::profile::{build_noise_model, density_matrix_bytes};
use cqam_sim::noise::{NoiseMethod, NoiseModel};
use cqam_vm::context::ExecutionContext;
use cqam_vm::ecall::OutputCapture;
use cqam_vm::fork::ForkManager;
use cqam_vm::isr::{MaskableTrap, UnhandledAction, UnhandledTrap};
use cqam_vm::monitor::{BreakpointTest, Inspection, SpmdMonitor, WorkerState, WorkerStatus};
use cqam_vm::step::{self, StepOutcome};

/// Result of a single step in the debugger engine.
#[derive(Debug, Clone)]
pub struct StepResult {
    /// Why execution stopped after this step (if it did).
    pub stopped_reason: Option<StopReason>,
    /// The instruction that was executed (if any).
    pub instruction_executed: Option<Instruction>,
    /// Thread 0 did not execute anything: its next instruction would block
    /// until other threads arrive (HATMS, HATME) or finish (HMERGE). Says
    /// what it is waiting for. Stepping again retries.
    pub waiting: Option<String>,
}

/// Reason execution paused.
#[derive(Debug, Clone, PartialEq)]
pub enum StopReason {
    /// A breakpoint fired. Contains the breakpoint ID.
    Breakpoint(usize),
    /// A watchpoint triggered. Contains the register name(s).
    Watchpoint(Vec<String>),
    /// The program halted (HALT, RET from the top level).
    Halted,
    /// A maskable trap with no ISR handler halted the program, as it does in
    /// cqam-run.
    TrapHalt(UnhandledTrap),
    /// Paused where an unhandled trap would halt the program (trap policy
    /// `stop`). Resuming halts, unless the policy is changed to `ignore`.
    TrapStop(UnhandledTrap),
    /// A worker thread reached breakpoint `id` at `pc`; all threads stopped.
    WorkerBreakpoint { thread: u16, pc: usize, id: usize },
    /// An error occurred.
    Error(String),
    /// PC went out of bounds.
    EndOfProgram,
    /// Max cycles exceeded.
    MaxCycles,
}

/// A density matrix at least this large (per register) draws a warning.
const DENSITY_MATRIX_WARN_BYTES: u64 = 1 << 30;

/// What the debugger does when thread 0 raises a trap that has no handler.
/// In cqam-run such a trap always halts the program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrapPolicy {
    /// Pause where the program would halt. Resuming halts, as cqam-run
    /// does, unless the policy has meanwhile been changed to `Ignore`.
    Stop,
    /// Halt at once, as cqam-run does.
    Halt,
    /// Run on as if the trap were masked. The run then differs from cqam-run.
    Ignore,
}

impl TrapPolicy {
    pub fn name(&self) -> &'static str {
        match self {
            TrapPolicy::Stop => "stop",
            TrapPolicy::Halt => "halt",
            TrapPolicy::Ignore => "ignore",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "stop" | "pause" => Some(TrapPolicy::Stop),
            "halt" => Some(TrapPolicy::Halt),
            "ignore" | "continue" => Some(TrapPolicy::Ignore),
            _ => None,
        }
    }
}

/// One [`TrapPolicy`] per maskable trap. Default: `Stop` for all.
#[derive(Debug, Clone, Copy)]
pub struct TrapPolicies([TrapPolicy; 3]);

impl Default for TrapPolicies {
    fn default() -> Self {
        TrapPolicies([TrapPolicy::Stop; 3])
    }
}

impl TrapPolicies {
    fn index(trap: &MaskableTrap) -> usize {
        MaskableTrap::ALL.iter().position(|t| t == trap).unwrap_or(0)
    }

    pub fn get(&self, trap: &MaskableTrap) -> TrapPolicy {
        self.0[Self::index(trap)]
    }

    pub fn set(&mut self, trap: &MaskableTrap, policy: TrapPolicy) {
        self.0[Self::index(trap)] = policy;
    }
}

/// Ways the current run departs from what cqam-run would do with the same
/// settings. Empty unless the user opted in; cleared on restart.
#[derive(Debug, Clone, Default)]
pub struct Divergence {
    /// Unhandled traps the program was allowed to run past, with counts.
    pub ignored_traps: Vec<(UnhandledTrap, u32)>,
    /// `fidelity_threshold` changed mid-run: (from, to, at cycle).
    pub threshold_changes: Vec<(f64, f64, usize)>,
    /// Values `set var` wrote, at their cycles.
    pub assignments: Vec<(Assignment, usize)>,
}

/// A value `set var` writes into thread 0's state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Assignment {
    Int(u8, i64),
    Float(u8, f64),
    Complex(u8, C64),
    Cmem(u32, i64),
}

impl std::fmt::Display for Assignment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Assignment::Int(r, v) => write!(f, "r{} = {}", r, v),
            Assignment::Float(r, v) => write!(f, "f{} = {}", r, v),
            Assignment::Complex(r, z) if z.1 < 0.0 => write!(f, "z{} = {}{}i", r, z.0, z.1),
            Assignment::Complex(r, z) => write!(f, "z{} = {}+{}i", r, z.0, z.1),
            Assignment::Cmem(addr, v) => write!(f, "cmem[{}] = {}", addr, v),
        }
    }
}

impl Divergence {
    pub fn is_empty(&self) -> bool {
        self.ignored_traps.is_empty()
            && self.threshold_changes.is_empty()
            && self.assignments.is_empty()
    }

    fn record_ignored(&mut self, trap: UnhandledTrap) {
        match self.ignored_traps.iter_mut().find(|(t, _)| *t == trap) {
            Some((_, count)) => *count += 1,
            None => self.ignored_traps.push((trap, 1)),
        }
    }

    /// One line per departure, for `info traps` and the end-of-run summary.
    pub fn describe(&self) -> Vec<String> {
        let ignored = self.ignored_traps.iter().map(|(t, n)| {
            format!(
                "ignored unhandled {} trap at PC 0x{:04X} ({}x); cqam-run halts there",
                t.trap, t.pc, n
            )
        });
        let thresholds = self.threshold_changes.iter().map(|(from, to, cycle)| {
            format!("fidelity_threshold changed from {} to {} at cycle {}", from, to, cycle)
        });
        let assignments = self.assignments.iter().map(|(a, cycle)| {
            format!("set var {} at cycle {}; cqam-run cannot change it", a, cycle)
        });
        ignored.chain(thresholds).chain(assignments).collect()
    }
}

/// The quantum simulator configuration in effect, for display.
#[derive(Debug, Clone)]
pub struct BackendInfo {
    /// Registers are density matrices (forced, or required by the noise method).
    pub density_matrix: bool,
    /// Density-matrix representation was requested explicitly.
    pub forced_density_matrix: bool,
    /// Qubits per register prepared by QPREP (CLI > pragma > default).
    pub qubits: u8,
    /// Active noise, if any.
    pub noise: Option<NoiseInfo>,
    /// RNG seed for measurements and noise trajectories.
    pub seed: u64,
    /// Purity below which QuantumError is raised (0 = off).
    pub fidelity_threshold: f64,
    /// The decoherence monitor the threshold applies to.
    pub monitor: cqam_core::config::DecoherenceMonitor,
    /// Largest density matrix the simulator will allocate, in bytes.
    pub density_matrix_limit: Option<u64>,
}

/// The active noise profile and how it is simulated.
#[derive(Debug, Clone)]
pub struct NoiseInfo {
    /// Profile as given: a built-in name or a `.toml` path.
    pub profile: String,
    /// Model name (the profile file's modality).
    pub model: String,
    /// Simulation method in effect.
    pub method: NoiseMethod,
    /// The method was chosen automatically.
    pub auto_method: bool,
    pub single_gate_time: f64,
    pub two_gate_time: f64,
    pub readout_noise: bool,
}

impl BackendInfo {
    /// Short tag for the status bar, e.g. `DM` or `SV noise=spin/traj`.
    pub fn short_label(&self) -> String {
        let repr = if self.density_matrix { "DM" } else { "SV" };
        match &self.noise {
            None => repr.to_string(),
            Some(n) => {
                let method = match n.method {
                    NoiseMethod::DensityMatrix => "dm",
                    NoiseMethod::Trajectory => "traj",
                };
                format!("{} noise={}/{}", repr, n.model, method)
            }
        }
    }

    /// Representation name, e.g. `density matrix`.
    pub fn representation(&self) -> &'static str {
        if self.density_matrix { "density matrix" } else { "statevector" }
    }

    /// One-line description, e.g.
    /// `density matrix, noise superconducting (density-matrix, auto), seed 7`.
    pub fn summary(&self) -> String {
        let noise = match &self.noise {
            None => "no noise".to_string(),
            Some(n) => format!(
                "noise {} ({}{})",
                n.profile,
                n.method.name(),
                if n.auto_method { ", auto" } else { "" }
            ),
        };
        format!("{}, {}, seed {}", self.representation(), noise, self.seed)
    }
}

/// Find the first instruction whose source line is `line` or later.
/// Returns `(address, actual_line)`.
fn resolve_line_in(source_lines: &[usize], line: usize) -> Option<(usize, usize)> {
    // Source lines never decrease in program order (`name: instr` puts a
    // label and an instruction on one line; the label comes first).
    source_lines.iter().position(|&l| l >= line).map(|addr| (addr, source_lines[addr]))
}

/// A fresh execution context for `program`, the one cqam-run starts from
/// ([`build_context`]), with ECALL output going to `capture`.
fn init_context(
    program: Vec<Instruction>,
    sim_config: &SimConfig,
    metadata: &ProgramMetadata,
    data: Option<&DataSection>,
    shared: Option<&SharedSection>,
    capture: OutputCapture,
) -> ExecutionContext {
    let no_shared = SharedSection::default();
    let mut ctx = build_context(program, sim_config, metadata, data, shared.unwrap_or(&no_shared))
        .expect(".data section larger than CMEM");
    ctx.output_capture = Some(capture);
    ctx
}

/// The debugger engine: wraps the VM with debugging instrumentation.
pub struct DebuggerEngine {
    /// The VM execution context.
    ctx: ExecutionContext,
    /// Fork manager for HFORK/HMERGE.
    fork_mgr: ForkManager,
    /// Quantum simulation backend.
    backend: SimulationBackend,
    /// Breakpoint table.
    pub breakpoints: BreakpointTable,
    /// Watchpoint table.
    pub watchpoints: WatchpointTable,
    /// Register snapshot taken before the last executed instruction, for
    /// change detection.
    prev_snapshot: RegisterSnapshot,
    /// What to do when thread 0 raises a trap that has no handler.
    pub trap_policies: TrapPolicies,
    /// How this run departs from cqam-run (empty unless opted in).
    divergence: Divergence,
    /// Increases whenever the machine state may have changed (a step,
    /// a restart): views cache derived data against it.
    state_version: u64,
    /// Thread whose state the panes show: 0, or an HFORK worker.
    selected_thread: u16,
    /// Whether HFORK workers run freely. When `false` (thread 0 stopped or
    /// single-stepping) they wait before their next instruction: all-stop.
    workers_run: bool,
    /// The selected worker's last stopped state, and its state before that
    /// (for change highlighting).
    worker_view: Option<WorkerView>,
    /// Program output captured from ECALLs.
    output: OutputCollector,
    /// Path to the loaded program file.
    program_path: PathBuf,
    /// Simulator configuration.
    sim_config: SimConfig,
    /// Program metadata (pragmas) stored for restart.
    metadata: ProgramMetadata,
    /// 1-based line of each program instruction (same length as the
    /// program). Real source lines when available, otherwise synthesized
    /// listing lines (see `synthetic_lines`).
    source_lines: Vec<usize>,
    /// True when the program has no source line information (e.g. it was
    /// loaded from a `.cqb` binary) and `source_lines` holds listing lines:
    /// line N is the Nth program entry, i.e. address N-1.
    synthetic_lines: bool,
    /// Noise model built from `sim_config.noise_model`.
    noise_model: Option<Arc<dyn NoiseModel>>,
    /// Requested noise method; `None` selects one from the register size.
    noise_method: Option<NoiseMethod>,
    /// RNG seed, kept across restarts so a session replays the same
    /// measurement outcomes and noise trajectories.
    seed: u64,
    /// PC of the breakpoint execution last stopped at: resuming executes
    /// that instruction instead of reporting the breakpoint again.
    resume_pc: Option<usize>,
    /// Traps execution paused at (policy `Stop`), delivered on resume.
    pending_traps: Vec<UnhandledTrap>,
    /// How many of `ctx.unhandled_traps` have been reported.
    traps_reported: usize,
}

/// Read-only views of the engine's state. The machine state changes only
/// through the engine's methods, which keep what depends on it in step
/// (`state_version`, the worker view, the divergence from cqam-run); the
/// breakpoint, watchpoint and trap-policy tables are the user's settings,
/// and commands edit them directly.
impl DebuggerEngine {
    /// Thread 0's execution context.
    pub fn ctx(&self) -> &ExecutionContext {
        &self.ctx
    }

    /// Thread 0's quantum backend.
    pub fn backend(&self) -> &SimulationBackend {
        &self.backend
    }

    /// How this run departs from cqam-run (empty unless opted in).
    pub fn divergence(&self) -> &Divergence {
        &self.divergence
    }

    /// Increases whenever the machine state may have changed (a step, a
    /// restart): views cache derived data against it.
    pub fn state_version(&self) -> u64 {
        self.state_version
    }

    /// The thread whose state the panes show: 0, or an HFORK worker.
    pub fn selected_thread(&self) -> u16 {
        self.selected_thread
    }

    /// Program output captured from ECALLs.
    pub fn output(&self) -> &OutputCollector {
        &self.output
    }

    /// Path to the loaded program file.
    pub fn program_path(&self) -> &Path {
        &self.program_path
    }

    /// The simulator configuration.
    pub fn sim_config(&self) -> &SimConfig {
        &self.sim_config
    }

    /// 1-based source line of each program instruction (see
    /// [`synthetic_lines`](Self::synthetic_lines)).
    pub fn source_lines(&self) -> &[usize] {
        &self.source_lines
    }

    /// Whether [`source_lines`](Self::source_lines) are listing lines, the
    /// program having no line information (a `.cqb` binary).
    pub fn synthetic_lines(&self) -> bool {
        self.synthetic_lines
    }

    /// Thread 0's execution context, to change it behind the engine's
    /// back in a test.
    #[cfg(test)]
    pub(crate) fn ctx_mut(&mut self) -> &mut ExecutionContext {
        &mut self.ctx
    }
}

impl DebuggerEngine {
    /// Create a new debugger engine from a program and configuration.
    pub fn new(
        program: Vec<Instruction>,
        program_path: PathBuf,
        sim_config: SimConfig,
    ) -> Result<Self, String> {
        Self::new_with_metadata(
            program,
            program_path,
            sim_config,
            &ProgramMetadata::default(),
            None,
        )
    }

    /// Create a debugger engine for a loaded program: applies its pragmas,
    /// preloads its `.data` and `.shared` sections, and records its source
    /// lines. This is how every program the user opens should be set up.
    ///
    /// Fails if the configured noise profile or method is invalid.
    pub fn from_parsed(
        parsed: ParsedProgram,
        program_path: PathBuf,
        sim_config: SimConfig,
    ) -> Result<Self, String> {
        let mut engine = Self::build(
            parsed.instructions,
            program_path,
            sim_config,
            &parsed.metadata,
            Some(&parsed.data_section),
            Some(&parsed.shared_section),
        )?;
        engine.set_source_lines(parsed.source_lines);
        Ok(engine)
    }

    /// Create a new debugger engine with full program metadata and data section.
    ///
    /// Applies pragma qubits from metadata (if no CLI override in sim_config),
    /// and pre-loads the `.data` section into CMEM.
    pub fn new_with_metadata(
        program: Vec<Instruction>,
        program_path: PathBuf,
        sim_config: SimConfig,
        metadata: &ProgramMetadata,
        data: Option<&DataSection>,
    ) -> Result<Self, String> {
        Self::build(program, program_path, sim_config, metadata, data, None)
    }

    fn build(
        program: Vec<Instruction>,
        program_path: PathBuf,
        sim_config: SimConfig,
        metadata: &ProgramMetadata,
        data: Option<&DataSection>,
        shared: Option<&SharedSection>,
    ) -> Result<Self, String> {
        let noise_model = sim_config
            .noise_profile()
            .map(|spec| build_noise_model(spec).map_err(|e| e.to_string()))
            .transpose()?;
        let noise_method = sim_config.requested_noise_method()?;
        // Checked here; init_backend builds it again.
        cqam_run::runner::sim_calibration(&sim_config).map_err(|e| e.to_string())?;
        let seed = sim_config.seed_or_random();

        let output = OutputCollector::new();
        let ctx = init_context(program, &sim_config, metadata, data, shared, output.capture());
        let prev_snapshot = RegisterSnapshot::capture(&ctx);

        let mut engine = Self {
            ctx,
            fork_mgr: ForkManager::new(),
            backend: SimulationBackend::new(),
            breakpoints: BreakpointTable::new(),
            watchpoints: WatchpointTable::new(),
            prev_snapshot,
            trap_policies: TrapPolicies::default(),
            divergence: Divergence::default(),
            state_version: 0,
            output,
            program_path,
            sim_config,
            metadata: metadata.clone(),
            source_lines: Vec::new(),
            synthetic_lines: true,
            noise_model,
            noise_method,
            seed,
            resume_pc: None,
            pending_traps: Vec::new(),
            traps_reported: 0,
            selected_thread: 0,
            workers_run: true,
            worker_view: None,
        };
        engine.fork_mgr.set_monitoring(true);
        engine.backend = engine.init_backend();
        engine.set_source_lines(Vec::new());
        Ok(engine)
    }

    /// Create a simulation backend for the current settings and program.
    fn init_backend(&self) -> SimulationBackend {
        let mut backend = SimulationBackend::new();
        let noise = self.noise_model.clone().map(|model| (model, self.effective_noise_method()));
        configure_sim_backend(&mut backend, &self.sim_config, noise, self.seed);
        // Checked when the engine was made.
        backend.set_calibration(cqam_run::runner::sim_calibration(&self.sim_config).ok().flatten());
        backend
    }

    /// The noise method in effect: the requested one, or the automatic
    /// choice for the program's register size.
    fn effective_noise_method(&self) -> NoiseMethod {
        self.noise_method
            .unwrap_or_else(|| self.sim_config.auto_noise_method(self.ctx.config.default_qubits))
    }

    /// The quantum simulator configuration in effect.
    pub fn backend_info(&self) -> BackendInfo {
        let noise = self.noise_model.as_ref().map(|model| {
            let method = self.effective_noise_method();
            NoiseInfo {
                profile: self.sim_config.noise_profile().unwrap_or_default().to_string(),
                model: model.name().to_string(),
                method,
                auto_method: self.noise_method.is_none(),
                single_gate_time: model.single_gate_time(),
                two_gate_time: model.two_gate_time(),
                readout_noise: model.has_readout_noise(),
            }
        });
        let noise_needs_dm = noise.as_ref().is_some_and(|n| n.method == NoiseMethod::DensityMatrix);
        BackendInfo {
            density_matrix: self.sim_config.force_density_matrix || noise_needs_dm,
            forced_density_matrix: self.sim_config.force_density_matrix,
            qubits: self.ctx.config.default_qubits,
            noise,
            seed: self.seed,
            fidelity_threshold: self.ctx.config.min_purity,
            monitor: self.ctx.config.monitor,
            density_matrix_limit: self.sim_config.density_matrix_limit(),
        }
    }

    /// A warning if density matrices for this program would be very large,
    /// or over the limit (QPREP then fails, as it does in cqam-run).
    pub fn density_matrix_warning(&self) -> Option<String> {
        let info = self.backend_info();
        if !info.density_matrix {
            return None;
        }
        let bytes = density_matrix_bytes(info.qubits);
        match info.density_matrix_limit {
            Some(limit) if bytes > limit => Some(format!(
                "Warning: a {}-qubit density matrix needs {}, over the {} limit: QPREP will \
                 fail. Use 'set backend sv', 'set noise-method trajectory', or 'set dm-limit'",
                info.qubits,
                format_bytes(bytes),
                format_bytes(limit)
            )),
            _ if bytes >= DENSITY_MATRIX_WARN_BYTES => Some(format!(
                "Warning: a {}-qubit density matrix needs {} per register; \
                 consider 'set backend sv' or 'set noise-method trajectory'",
                info.qubits,
                format_bytes(bytes)
            )),
            _ => None,
        }
    }

    /// A note when the configuration asks for shots: the debugger runs the
    /// program once, as cqam-run does without them.
    pub fn shots_note(&self) -> Option<String> {
        self.sim_config.shots.map(|shots| {
            format!(
                "Note: shots ({}) are not replayed here: the debugger runs the program once, \
                 as cqam-run does without --shots. With them, cqam-run replays each quantum \
                 section and H registers hold histograms of every shot",
                shots
            )
        })
    }

    /// Thread count while thread 0 is inside an HFORK..HMERGE region with
    /// worker threads running; `None` otherwise.
    pub fn parallel_region(&self) -> Option<u16> {
        (self.ctx.psw.forked && self.ctx.thread_count > 1).then_some(self.ctx.thread_count)
    }

    /// Unhandled traps that halted worker threads, reported once each (they
    /// reach thread 0 at HMERGE). Thread 0's own arrive as stop reasons.
    pub fn take_worker_traps(&mut self) -> Vec<UnhandledTrap> {
        let new = self.ctx.unhandled_traps[self.traps_reported..]
            .iter()
            .filter(|t| t.thread_id != 0)
            .cloned()
            .collect();
        self.traps_reported = self.ctx.unhandled_traps.len();
        new
    }

    /// Set `fidelity_threshold` (0 disables the check). It applies at once
    /// and after restarts; changing it mid-run is recorded as a divergence.
    pub fn set_fidelity_threshold(&mut self, threshold: f64) {
        let old = self.ctx.config.min_purity;
        self.sim_config.fidelity_threshold = Some(threshold);
        self.ctx.config.min_purity = threshold;
        if self.cycle_count() > 0 && old != threshold {
            self.divergence.threshold_changes.push((old, threshold, self.cycle_count()));
        }
    }

    /// Write a register or a CMEM cell of thread 0 (`set var`), recorded
    /// as a departure from cqam-run. The value depends on no measurement.
    pub fn assign(&mut self, assignment: Assignment) -> Result<(), String> {
        let written = match assignment {
            Assignment::Int(r, v) => self.ctx.iregs.set(r, v),
            Assignment::Float(r, v) => self.ctx.fregs.set(r, v),
            Assignment::Complex(r, z) => self.ctx.zregs.set(r, z),
            Assignment::Cmem(addr, v) => self.ctx.cmem_store(addr, v),
        };
        written.map_err(|e| e.to_string())?;
        self.state_version += 1;
        self.divergence.assignments.push((assignment, self.cycle_count()));
        Ok(())
    }

    /// Instructions thread 0 has executed (`ctx.cycle_count`).
    pub fn cycle_count(&self) -> usize {
        self.ctx.cycle_count
    }

    /// Thread 0's cycle limit (`ctx.config.max_cycles`).
    pub fn max_cycles(&self) -> usize {
        self.ctx.config.max_cycles.unwrap_or(usize::MAX)
    }

    /// Set the cycle limit; raising it lets a run stopped at the limit go on.
    pub fn set_max_cycles(&mut self, max_cycles: usize) {
        self.sim_config.max_cycles = Some(max_cycles);
        // Workers forked from now on get the new limit.
        self.ctx.config.max_cycles = Some(max_cycles);
    }

    // ------------------------------------------------------------------
    // HFORK worker threads
    // ------------------------------------------------------------------

    /// The current parallel region's worker monitor.
    pub fn monitor(&self) -> Option<&Arc<SpmdMonitor>> {
        self.fork_mgr.monitor()
    }

    /// Statuses of the current region's worker threads (thread 1 first).
    pub fn worker_statuses(&self) -> Vec<WorkerStatus> {
        self.monitor().map(|m| m.statuses()).unwrap_or_default()
    }

    /// Let workers run freely (`continue`), or stop them before their next
    /// instruction (all-stop: thread 0 stopped or stepping on its own).
    pub fn set_workers_running(&mut self, run: bool) {
        self.workers_run = run;
        if let Some(monitor) = self.fork_mgr.monitor() {
            if run {
                monitor.set_breakpoints(Some(self.worker_breakpoint_test()));
                // A worker at a breakpoint stops everything until reported.
                if !monitor.has_hit() {
                    monitor.resume_all();
                }
            } else {
                monitor.pause_all();
                // Show a consistent stop: every worker at an instruction
                // boundary (unless one is inside a very long instruction).
                monitor.wait_all_stopped(Duration::from_secs(1));
            }
        }
    }

    /// Whether HFORK workers run freely (see [`set_workers_running`](Self::set_workers_running)).
    pub fn workers_running(&self) -> bool {
        self.workers_run
    }

    /// Breakpoints as workers check them: a snapshot of the table.
    fn worker_breakpoint_test(&self) -> BreakpointTest {
        let table = self.breakpoints.clone();
        Arc::new(move |ctx: &ExecutionContext| {
            let instr = ctx.program.get(ctx.pc)?;
            table.check(ctx.pc, instr).into_iter().find(|&id| {
                table
                    .get(id)
                    .is_some_and(|bp| bp.condition.as_ref().is_none_or(|c| c.evaluate(ctx)))
            })
        })
    }

    /// Show `thread` in the panes: 0, or a worker of the current region.
    pub fn select_thread(&mut self, thread: u16) -> Result<(), String> {
        if thread != 0 {
            let Some(threads) = self.parallel_region() else {
                return Err("Only thread 0 runs outside HFORK..HMERGE".into());
            };
            if thread >= threads {
                return Err(format!("No thread {}: threads 0-{} are running", thread, threads - 1));
            }
        }
        self.selected_thread = thread;
        self.worker_view = None;
        self.refresh_worker_view();
        Ok(())
    }

    /// Execute `count` instructions of a paused worker, the other threads
    /// staying where they are. Waits (up to a few seconds) for it to stop
    /// again and returns its status.
    pub fn step_worker(&mut self, thread: u16, count: u32) -> Result<WorkerStatus, String> {
        let monitor = self.monitor().cloned().ok_or("No parallel region")?;
        let status = monitor.status(thread).ok_or(format!("No thread {}", thread))?;
        match status.state {
            WorkerState::Paused => {}
            WorkerState::AtBarrier(name) => {
                return Err(format!(
                    "Thread {} is waiting at {} for the other threads; 'continue' runs them",
                    thread, name
                ));
            }
            WorkerState::Running => {
                return Err(format!("Thread {} is running; 'continue' or Ctrl+C first", thread));
            }
            _ => return Err(format!("Thread {} has left the parallel region", thread)),
        }
        self.workers_run = false;
        monitor.pause_all();
        monitor.step(thread, count);
        let status = monitor
            .wait_until_stopped(thread, Duration::from_secs(5))
            .ok_or(format!("No thread {}", thread))?;
        self.state_version += 1;
        self.refresh_worker_view();
        Ok(status)
    }

    /// Run `inspection` on a paused worker's own thread and backend.
    pub fn inspect_worker(&self, thread: u16, inspection: Inspection) -> bool {
        self.monitor().is_some_and(|m| m.inspect(thread, inspection))
    }

    /// Update the selected worker's view from its monitor. Falls back to
    /// thread 0 when the region is over.
    pub fn refresh_worker_view(&mut self) {
        if self.selected_thread == 0 {
            self.worker_view = None;
            return;
        }
        let Some(status) = self.monitor().and_then(|m| m.status(self.selected_thread)) else {
            self.selected_thread = 0;
            self.worker_view = None;
            return;
        };
        let prev = match (&self.worker_view, &status.snapshot) {
            (Some(view), Some(_)) if view.status.version == status.version => view.prev.clone(),
            (Some(view), _) => view
                .status
                .snapshot
                .as_deref()
                .map(RegisterSnapshot::capture)
                .unwrap_or_else(|| view.prev.clone()),
            (None, Some(snap)) => RegisterSnapshot::capture(snap),
            (None, None) => RegisterSnapshot::capture(&self.ctx),
        };
        self.worker_view = Some(WorkerView { status, prev });
    }

    /// The selected worker's view, when a worker is selected.
    pub fn worker_view(&self) -> Option<&WorkerView> {
        self.worker_view.as_ref()
    }

    /// The context the panes show: the selected worker's last stopped
    /// state, or thread 0's. `None` while the selected worker is running.
    pub fn view_ctx(&self) -> Option<&ExecutionContext> {
        match &self.worker_view {
            Some(view) => view.status.snapshot.as_deref(),
            None => Some(&self.ctx),
        }
    }

    /// The PC of the thread the panes show.
    pub fn view_pc(&self) -> usize {
        self.worker_view.as_ref().map_or(self.ctx.pc, |v| v.status.pc)
    }

    /// One-line summary of the parallel region for the status bar, e.g.
    /// `HFORK x4: 2 paused, 1 at HATMS`.
    pub fn threads_summary(&self) -> Option<String> {
        let threads = self.parallel_region()?;
        let statuses = self.worker_statuses();
        let mut counts: Vec<(String, usize)> = Vec::new();
        for status in &statuses {
            let label = worker_state_label(&status.state);
            match counts.iter_mut().find(|(l, _)| *l == label) {
                Some((_, n)) => *n += 1,
                None => counts.push((label, 1)),
            }
        }
        let parts: Vec<String> =
            counts.iter().map(|(label, n)| format!("{} {}", n, label)).collect();
        Some(if parts.is_empty() {
            format!("HFORK x{}", threads)
        } else {
            format!("HFORK x{}: {}", threads, parts.join(", "))
        })
    }

    /// Register values before the last step of the viewed thread.
    pub fn view_prev_snapshot(&self) -> &RegisterSnapshot {
        self.worker_view.as_ref().map_or(&self.prev_snapshot, |v| &v.prev)
    }

    /// If thread 0's next instruction would block because other threads
    /// have not arrived at the barrier, or not finished (HMERGE), what it
    /// waits for. Blocking would freeze the debugger. At HMERGE, breaks the
    /// barrier as executing HMERGE would.
    fn thread0_would_wait(&self, instr: &Instruction) -> Option<String> {
        let others = self.ctx.thread_count.checked_sub(1).filter(|&n| n > 0)?;
        if !self.ctx.psw.forked || self.ctx.thread_id != 0 {
            return None;
        }
        let paused_note = if self.monitor().is_some_and(|m| m.is_paused()) {
            " (other threads are paused: 'continue' runs them)"
        } else {
            ""
        };
        if let Some(name) = cqam_vm::hybrid::barrier_wait(&self.ctx, instr) {
            let barrier = self.fork_mgr.get_barrier()?;
            if barrier.is_broken() || barrier.is_cancelled() {
                return None; // fails at once
            }
            let arrived = barrier.arrived();
            return (arrived < others).then(|| {
                format!(
                    "Thread 0 waiting at {}: {} of {} other threads arrived{}",
                    name, arrived, others, paused_note
                )
            });
        }
        let live_qreg = self.ctx.qregs.iter().any(Option::is_some); // HMERGE fails at once
        if matches!(instr, Instruction::HMerge) && !live_qreg && !self.fork_mgr.workers_finished() {
            // As HMERGE does first: threads waiting at the barrier can never
            // be released now; they fail instead of waiting forever.
            if let Some(barrier) = self.fork_mgr.get_barrier() {
                barrier.break_with(
                    "thread 0 reached HMERGE, so the barrier can never complete".into(),
                );
            }
            let done = self.worker_statuses().iter().filter(|w| w.state.is_done()).count();
            return Some(format!(
                "Thread 0 waiting at HMERGE: {} of {} other threads finished{}",
                done, others, paused_note
            ));
        }
        None
    }

    /// Set the density-matrix memory limit in GiB (0 = unlimited). Applies
    /// to registers created from now on.
    pub fn set_density_matrix_limit_gib(&mut self, gib: f64) {
        self.sim_config.max_density_matrix_gib = Some(gib);
        self.backend.set_density_matrix_limit(self.sim_config.density_matrix_limit());
    }

    // -----------------------------------------------------------------
    // Backend settings. These change the configuration only: restart the
    // program to apply them.
    // -----------------------------------------------------------------

    /// Represent registers as density matrices (`true`) or statevectors.
    pub fn set_density_matrix(&mut self, on: bool) {
        self.sim_config.force_density_matrix = on;
    }

    /// Select a noise profile (built-in name or `.toml` path), or none.
    pub fn set_noise(&mut self, spec: Option<&str>) -> Result<(), String> {
        let spec = spec.filter(|s| *s != "none");
        self.noise_model =
            spec.map(|s| build_noise_model(s).map_err(|e| e.to_string())).transpose()?;
        self.sim_config.noise_model = spec.map(str::to_string);
        Ok(())
    }

    /// Select the noise method, or `None` to choose from the register size.
    pub fn set_noise_method(&mut self, method: Option<NoiseMethod>) {
        self.noise_method = method;
        self.sim_config.noise_method = method.map(|m| m.name().to_string());
    }

    /// Set the RNG seed used from the next restart on.
    pub fn set_seed(&mut self, seed: u64) {
        self.seed = seed;
    }

    /// Install the source line table (parallel to the program) used for line
    /// breakpoints and the CODE pane line column. An empty table means no
    /// source is available, so listing lines (one per program entry, starting
    /// at 1) are synthesized instead.
    fn set_source_lines(&mut self, source_lines: Vec<usize>) {
        self.synthetic_lines = source_lines.is_empty();
        self.source_lines = if self.synthetic_lines {
            (1..=self.ctx.program.len()).collect()
        } else {
            debug_assert_eq!(source_lines.len(), self.ctx.program.len());
            source_lines
        };
    }

    /// Test helper: attach a source line table (see `set_source_lines`).
    #[cfg(test)]
    pub fn with_source_lines(mut self, source_lines: Vec<usize>) -> Self {
        self.set_source_lines(source_lines);
        self
    }

    /// Resolve a 1-based source line to the first instruction on or after it.
    ///
    /// Returns `(address, actual_line)`, or `None` if no code exists at or
    /// after `line`.
    pub fn resolve_line(&self, line: usize) -> Option<(usize, usize)> {
        resolve_line_in(&self.source_lines, line)
    }

    /// Program output produced since the last call, as complete lines.
    /// Output not yet ended by a newline stays pending (see
    /// `OutputCollector::pending`) until the program halts.
    pub fn take_output(&mut self) -> Vec<OutputLine> {
        let mut lines = self.output.collect(self.cycle_count());
        let terminated = self.ctx.psw.trap_halt || self.ctx.pc >= self.ctx.program.len();
        if terminated {
            lines.extend(self.output.flush(self.cycle_count()));
        }
        lines
    }

    /// End the pending line of program output, if any (see
    /// [`take_output`](Self::take_output), which leaves it pending).
    pub fn flush_output(&mut self) -> Option<OutputLine> {
        self.output.flush(self.cycle_count())
    }

    /// Execute a single instruction with full debugger instrumentation.
    pub fn step_one(&mut self) -> StepResult {
        let stop = |reason| StepResult {
            stopped_reason: Some(reason),
            instruction_executed: None,
            waiting: None,
        };

        // 0. Resuming from a trap stop: the trap now takes effect.
        if let Some(trap) = self.deliver_pending_traps() {
            return stop(StopReason::TrapHalt(trap));
        }

        // A worker thread reached a breakpoint: everything has stopped.
        if let Some(hit) = self.monitor().and_then(|m| m.take_hit()) {
            self.breakpoints.record_hit(hit.breakpoint);
            self.workers_run = false;
            return stop(StopReason::WorkerBreakpoint {
                thread: hit.thread_id,
                pc: hit.pc,
                id: hit.breakpoint,
            });
        }

        // 1. Check PC bounds, then 2. the cycle limit.
        match step::cannot_step(&self.ctx) {
            Some(StepOutcome::CycleLimit { .. }) => return stop(StopReason::MaxCycles),
            Some(_) => return stop(StopReason::EndOfProgram),
            None => {}
        }

        // 3. Clone instruction at current PC.
        let instr = self.ctx.program[self.ctx.pc].clone();

        // 4. Check breakpoints (address, class, conditional), unless we are
        //    resuming from the breakpoint that stopped us here.
        let resuming = self.resume_pc.take() == Some(self.ctx.pc);
        if !resuming && let Some(bp_id) = self.first_firing_breakpoint(&instr) {
            self.breakpoints.record_hit(bp_id);
            self.resume_pc = Some(self.ctx.pc);
            return stop(StopReason::Breakpoint(bp_id));
        }

        // HATME ends thread 0's turn in the atomic section before it waits
        // at the barrier: the other threads take theirs meanwhile, which
        // they could not if the debugger held thread 0 back at HATME.
        if matches!(instr, Instruction::HAtmE) {
            cqam_vm::hybrid::end_atomic_turn(&mut self.ctx, &self.fork_mgr);
        }

        // Do not block in a barrier or join: the UI would freeze, and
        // Ctrl+C could not interrupt. Retrying does not stop at this PC's
        // breakpoints again.
        if let Some(waiting) = self.thread0_would_wait(&instr) {
            self.resume_pc = Some(self.ctx.pc);
            return StepResult {
                stopped_reason: None,
                instruction_executed: None,
                waiting: Some(waiting),
            };
        }

        // 5. Snapshot registers for change detection.
        self.prev_snapshot = RegisterSnapshot::capture(&self.ctx);

        // 6. Execute (ECALL output is captured by the VM, see `take_output`),
        //    and 7. dispatch the traps it raised: the VM's step, as in
        //    cqam-run. Traps with handlers jump to them as usual; for traps
        //    without one, the trap policy chooses between halting (`Halt`,
        //    as cqam-run), pausing first (`Stop`) and running on (`Ignore`).
        let pc = self.ctx.pc;
        self.state_version += 1;
        let program = Arc::clone(&self.ctx.program);
        let policies = self.trap_policies;
        let mut deferred: Vec<(MaskableTrap, TrapPolicy)> = Vec::new();
        let outcome = step::step_with(
            &mut self.ctx,
            &program,
            &mut self.fork_mgr,
            &mut self.backend,
            |trap| match policies.get(trap) {
                TrapPolicy::Halt => UnhandledAction::Halt,
                policy => {
                    deferred.push((trap.clone(), policy));
                    UnhandledAction::Suppress
                }
            },
        );
        let halted_by = match outcome {
            Err(e) => {
                return StepResult {
                    stopped_reason: Some(StopReason::Error(format!("{}", e))),
                    instruction_executed: Some(instr),
                    waiting: None,
                };
            }
            Ok(StepOutcome::Halted { trap }) => trap,
            Ok(_) => None,
        };

        // A new parallel region: its workers start paused; they run now if
        // execution is free-running, and check breakpoints.
        if matches!(instr, Instruction::HFork) && self.monitor().is_some() {
            self.set_workers_running(self.workers_run);
        }

        let stopped_at = self.defer_traps(pc, deferred, halted_by.is_some());
        let executed = |reason| StepResult {
            stopped_reason: Some(reason),
            instruction_executed: Some(instr.clone()),
            waiting: None,
        };

        // 8. Check for halt.
        if let Some(trap) = halted_by {
            return executed(StopReason::TrapHalt(trap));
        }
        if self.ctx.psw.trap_halt {
            return executed(StopReason::Halted);
        }
        if let Some(trap) = stopped_at {
            return executed(StopReason::TrapStop(trap));
        }

        // 9. Check watchpoints.
        let triggered = self.watchpoints.check(&self.prev_snapshot, &self.ctx);
        StepResult {
            stopped_reason: (!triggered.is_empty()).then_some(StopReason::Watchpoint(triggered)),
            instruction_executed: Some(instr),
            waiting: None,
        }
    }

    /// The first enabled breakpoint at the current PC whose condition holds.
    fn first_firing_breakpoint(&self, instr: &Instruction) -> Option<usize> {
        self.breakpoints.check(self.ctx.pc, instr).into_iter().find(|&id| {
            self.breakpoints
                .get(id)
                .is_some_and(|bp| bp.condition.as_ref().is_none_or(|c| c.evaluate(&self.ctx)))
        })
    }

    /// The traps with no handler raised by the instruction at `pc` whose
    /// policy is not `Halt` (`deferred`): an ignored one is recorded as a
    /// divergence; unless a trap halted the thread (`halted`), execution
    /// pauses at the first of those with `Stop`, which take effect when it
    /// resumes.
    ///
    /// Returns the trap execution should pause at.
    fn defer_traps(
        &mut self,
        pc: usize,
        deferred: Vec<(MaskableTrap, TrapPolicy)>,
        halted: bool,
    ) -> Option<UnhandledTrap> {
        let mut stopped_at = None;
        for (trap, policy) in deferred {
            let record = UnhandledTrap { trap, pc, thread_id: self.ctx.thread_id };
            if policy == TrapPolicy::Ignore {
                self.divergence.record_ignored(record);
            } else if !halted {
                stopped_at.get_or_insert(record.clone());
                self.pending_traps.push(record);
            }
        }
        stopped_at
    }

    /// Apply the traps execution paused at: halt as cqam-run does, unless
    /// the trap's policy is now `Ignore`. Returns the trap that halted.
    fn deliver_pending_traps(&mut self) -> Option<UnhandledTrap> {
        let mut halted_by = None;
        for trap in std::mem::take(&mut self.pending_traps) {
            if self.trap_policies.get(&trap.trap) == TrapPolicy::Ignore {
                self.divergence.record_ignored(trap);
            } else {
                self.ctx.psw.trap_halt = true;
                self.ctx.unhandled_traps.push(trap.clone());
                halted_by.get_or_insert(trap);
            }
        }
        halted_by
    }

    /// The trap execution is paused at, if any (see [`TrapPolicy::Stop`]).
    pub fn pending_trap(&self) -> Option<&UnhandledTrap> {
        self.pending_traps.first()
    }

    /// Reset the VM to initial state with a freshly reloaded program,
    /// re-applying its pragmas and re-preloading its `.data` and `.shared`
    /// sections. The current backend settings (representation, noise, seed)
    /// take effect.
    ///
    /// Keeps breakpoints and watchpoints across restarts. Line and label
    /// breakpoints are re-resolved against the new program so they follow
    /// source edits; the IDs of any that no longer map to code are disabled
    /// and returned.
    pub fn restart(&mut self, parsed: ParsedProgram) -> Vec<usize> {
        // A fresh capture: HFORK workers left over from the previous run
        // must not write into this one.
        self.output = OutputCollector::new();
        self.ctx = init_context(
            parsed.instructions,
            &self.sim_config,
            &parsed.metadata,
            Some(&parsed.data_section),
            Some(&parsed.shared_section),
            self.output.capture(),
        );
        self.metadata = parsed.metadata;
        // Cancels and joins workers of a parallel region left unfinished.
        self.fork_mgr.cancel();
        self.fork_mgr = ForkManager::new();
        self.fork_mgr.set_monitoring(true);
        self.selected_thread = 0;
        self.worker_view = None;
        self.backend = self.init_backend();
        self.prev_snapshot = RegisterSnapshot::capture(&self.ctx);
        self.resume_pc = None;
        self.pending_traps.clear();
        self.traps_reported = 0;
        self.divergence = Divergence::default();
        self.state_version += 1;
        self.set_source_lines(parsed.source_lines);
        // Breakpoints and watchpoints are preserved across restarts.
        self.rebind_breakpoints()
    }

    /// Replace the program with another one (keeping breakpoints,
    /// watchpoints, and backend settings) and start it from the beginning.
    /// Returns the IDs of breakpoints disabled because they no longer map to
    /// code.
    pub fn load(&mut self, parsed: ParsedProgram, program_path: PathBuf) -> Vec<usize> {
        self.program_path = program_path;
        self.restart(parsed)
    }

    /// Re-resolve line and label breakpoints against the current program.
    /// Returns the IDs of breakpoints that were disabled because their line
    /// or label no longer exists.
    pub fn rebind_breakpoints(&mut self) -> Vec<usize> {
        let source_lines = &self.source_lines;
        let labels: &HashMap<String, usize> = &self.ctx.labels;
        let mut unresolved =
            self.breakpoints.rebind_lines(|line| resolve_line_in(source_lines, line));
        unresolved.extend(self.breakpoints.rebind_labels(|name| labels.get(name).copied()));
        unresolved.sort_unstable();
        unresolved
    }
}

/// Short description of a worker's state (`info threads`, status bar).
pub fn worker_state_label(state: &WorkerState) -> String {
    match state {
        WorkerState::Running => "running".into(),
        WorkerState::Paused => "paused".into(),
        WorkerState::AtBarrier(name) => format!("at {}", name),
        WorkerState::Finished => "merged".into(),
        WorkerState::Halted => "halted".into(),
        WorkerState::Failed(_) => "failed".into(),
    }
}

/// A worker thread as the panes show it.
#[derive(Debug, Clone)]
pub struct WorkerView {
    pub status: WorkerStatus,
    /// Its registers before its last step (change highlighting).
    pub prev: RegisterSnapshot,
}

/// Format a byte count with a binary unit, e.g. `1.0 GiB`.
pub fn format_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 { format!("{} B", bytes) } else { format!("{:.1} {}", value, UNITS[unit]) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cqam_core::instruction::Instruction;
    use cqam_core::instruction::ProcId;
    use cqam_core::quantum_backend::QuantumBackend;
    use std::path::PathBuf;

    /// Helper: create a DebuggerEngine from a program slice with default config.
    fn make_engine(program: Vec<Instruction>) -> DebuggerEngine {
        DebuggerEngine::new(program, PathBuf::from("test.cqam"), SimConfig::default()).unwrap()
    }

    /// Helper: a ParsedProgram with only instructions and source lines.
    fn parsed(instructions: Vec<Instruction>, source_lines: Vec<usize>) -> ParsedProgram {
        ParsedProgram {
            instructions,
            source_lines,
            metadata: ProgramMetadata::default(),
            data_section: DataSection::default(),
            shared_section: SharedSection::default(),
            private_section: Default::default(),
            warnings: Vec::new(),
        }
    }

    // ---------------------------------------------------------------
    // Construction
    // ---------------------------------------------------------------

    #[test]
    fn new_engine_initial_state() {
        let engine = make_engine(vec![Instruction::ILdi { dst: 0, imm: 42 }, Instruction::Halt]);
        assert_eq!(engine.ctx.pc, 0, "PC should start at 0");
        assert_eq!(engine.cycle_count(), 0, "cycle count should start at 0");
        assert_eq!(engine.ctx.program.len(), 2, "program length should match");
        assert!(engine.breakpoints.is_empty(), "no breakpoints initially");
        assert!(engine.watchpoints.is_empty(), "no watchpoints initially");
    }

    // ---------------------------------------------------------------
    // Stepping and cycle counting
    // ---------------------------------------------------------------

    #[test]
    fn step_advances_pc_and_cycle() {
        let mut engine = make_engine(vec![
            Instruction::ILdi { dst: 0, imm: 42 },
            Instruction::ILdi { dst: 1, imm: 7 },
            Instruction::Halt,
        ]);

        let r1 = engine.step_one();
        assert!(r1.stopped_reason.is_none(), "first step should not stop");
        assert!(r1.instruction_executed.is_some(), "should report executed instruction");
        assert_eq!(engine.ctx.pc, 1, "PC should advance to 1 after first step");
        assert_eq!(engine.cycle_count(), 1, "cycle count should be 1");

        let r2 = engine.step_one();
        assert!(r2.stopped_reason.is_none(), "second step should not stop");
        assert_eq!(engine.ctx.pc, 2, "PC should advance to 2");
        assert_eq!(engine.cycle_count(), 2, "cycle count should be 2");
    }

    #[test]
    fn step_ildi_sets_register_value() {
        let mut engine =
            make_engine(vec![Instruction::ILdi { dst: 3, imm: 99 }, Instruction::Halt]);
        engine.step_one();
        assert_eq!(engine.ctx.iregs.as_slice()[3], 99, "R3 should contain the loaded immediate");
    }

    // ---------------------------------------------------------------
    // Halt detection
    // ---------------------------------------------------------------

    #[test]
    fn halt_instruction_stops_engine() {
        let mut engine = make_engine(vec![Instruction::Halt]);

        let result = engine.step_one();
        assert!(
            matches!(result.stopped_reason, Some(StopReason::Halted)),
            "stepping a Halt instruction should produce StopReason::Halted"
        );
        assert!(
            result.instruction_executed.is_some(),
            "should still report the executed instruction"
        );
    }

    // ---------------------------------------------------------------
    // End-of-program detection
    // ---------------------------------------------------------------

    #[test]
    fn end_of_program_when_pc_past_end() {
        let mut engine = make_engine(vec![Instruction::ILdi { dst: 0, imm: 1 }]);
        // First step executes ILdi, PC advances to 1 (past end).
        let r1 = engine.step_one();
        assert!(r1.stopped_reason.is_none(), "ILdi should succeed");

        // Second step: PC is out of bounds.
        let r2 = engine.step_one();
        assert!(
            matches!(r2.stopped_reason, Some(StopReason::EndOfProgram)),
            "should report EndOfProgram when PC is past program end"
        );
        assert!(r2.instruction_executed.is_none(), "no instruction executed when out of bounds");
    }

    // ---------------------------------------------------------------
    // Breakpoint hit detection
    // ---------------------------------------------------------------

    #[test]
    fn breakpoint_fires_at_target_pc() {
        let mut engine = make_engine(vec![
            Instruction::ILdi { dst: 0, imm: 1 },
            Instruction::ILdi { dst: 1, imm: 2 },
            Instruction::Halt,
        ]);

        let bp_id = engine.breakpoints.add_address(1);

        // Step the first instruction -- should succeed (breakpoint is at PC 1, not PC 0).
        let r1 = engine.step_one();
        assert!(r1.stopped_reason.is_none(), "should not stop at PC 0");

        // Step at PC 1 -- should hit the breakpoint.
        let r2 = engine.step_one();
        assert!(
            matches!(r2.stopped_reason, Some(StopReason::Breakpoint(id)) if id == bp_id),
            "should hit breakpoint at PC 1"
        );
        // Breakpoint fires BEFORE executing, so no instruction_executed.
        assert!(r2.instruction_executed.is_none(), "breakpoint stops before execution");
        // PC should NOT have advanced -- the instruction at PC 1 was not executed.
        assert_eq!(engine.ctx.pc, 1, "PC should remain at 1 (breakpoint pre-empts execution)");
    }

    #[test]
    fn disabled_breakpoint_does_not_fire() {
        let mut engine = make_engine(vec![
            Instruction::ILdi { dst: 0, imm: 1 },
            Instruction::ILdi { dst: 1, imm: 2 },
            Instruction::Halt,
        ]);

        let bp_id = engine.breakpoints.add_address(1);
        engine.breakpoints.disable(bp_id);

        // Step past PC 0 and into PC 1.
        engine.step_one();
        let r2 = engine.step_one();
        assert!(r2.stopped_reason.is_none(), "disabled breakpoint should not fire");
    }

    #[test]
    fn breakpoint_hit_count_increments() {
        let mut engine = make_engine(vec![Instruction::ILdi { dst: 0, imm: 0 }, Instruction::Halt]);

        let bp_id = engine.breakpoints.add_address(0);

        // First hit.
        let r = engine.step_one();
        assert!(matches!(r.stopped_reason, Some(StopReason::Breakpoint(_))));
        assert_eq!(engine.breakpoints.get(bp_id).unwrap().hit_count, 1);
    }

    // Resuming from a breakpoint executes the instruction it stopped at
    // instead of hitting the same breakpoint again.
    #[test]
    fn resuming_from_breakpoint_executes_the_instruction() {
        let mut engine = make_engine(vec![
            Instruction::ILdi { dst: 0, imm: 1 },
            Instruction::ILdi { dst: 1, imm: 2 },
            Instruction::Halt,
        ]);
        let bp_id = engine.breakpoints.add_address(1);

        engine.step_one();
        assert!(
            matches!(engine.step_one().stopped_reason, Some(StopReason::Breakpoint(id)) if id == bp_id)
        );
        let r = engine.step_one();
        assert!(r.stopped_reason.is_none(), "resume must not re-hit the breakpoint");
        assert_eq!(engine.ctx.iregs.as_slice()[1], 2);
        assert_eq!(engine.ctx.pc, 2);
    }

    #[test]
    fn breakpoint_in_loop_fires_every_iteration() {
        let prog = cqam_core::parser::parse_program(
            "ILDI R0, 3\nLABEL: loop\nIDEC R0, R0\nJIF R0, loop\nHALT\n",
        )
        .unwrap();
        let mut engine =
            DebuggerEngine::from_parsed(prog, PathBuf::from("t.cqam"), SimConfig::default())
                .unwrap();
        let body = engine.ctx.labels["loop"] + 1;
        let bp_id = engine.breakpoints.add_address(body);

        let mut hits = 0;
        loop {
            match engine.step_one().stopped_reason {
                Some(StopReason::Breakpoint(id)) if id == bp_id => hits += 1,
                Some(StopReason::Halted) => break,
                Some(other) => panic!("unexpected stop: {:?}", other),
                None => {}
            }
        }
        assert_eq!(hits, 3);
        assert_eq!(engine.breakpoints.get(bp_id).unwrap().hit_count, 3);
    }

    // Changes highlighted after a breakpoint stop are those of the last
    // instruction that actually executed.
    #[test]
    fn breakpoint_stop_keeps_change_highlights() {
        let mut engine = make_engine(vec![Instruction::ILdi { dst: 4, imm: 9 }, Instruction::Halt]);
        engine.breakpoints.add_address(1);
        engine.step_one();
        assert!(matches!(engine.step_one().stopped_reason, Some(StopReason::Breakpoint(_))));
        assert!(engine.prev_snapshot.ireg_changed(&engine.ctx, 4));
    }

    // ---------------------------------------------------------------
    // Watchpoint triggering
    // ---------------------------------------------------------------

    #[test]
    fn watchpoint_triggers_on_register_change() {
        let mut engine =
            make_engine(vec![Instruction::ILdi { dst: 0, imm: 42 }, Instruction::Halt]);

        let wp = watchpoint::Watchpoint::parse("R0").unwrap();
        engine.watchpoints.add(wp);

        let result = engine.step_one();
        assert!(
            matches!(result.stopped_reason, Some(StopReason::Watchpoint(ref regs)) if regs.contains(&"R0".to_string())),
            "watchpoint should trigger when R0 changes from 0 to 42"
        );
    }

    #[test]
    fn watchpoint_does_not_trigger_when_value_unchanged() {
        let mut engine = make_engine(vec![
            Instruction::ILdi { dst: 0, imm: 0 }, // R0 stays 0
            Instruction::Halt,
        ]);

        let wp = watchpoint::Watchpoint::parse("R0").unwrap();
        engine.watchpoints.add(wp);

        let result = engine.step_one();
        // ILdi sets R0 to 0, but R0 was already 0, so no change.
        assert!(
            result.stopped_reason.is_none(),
            "watchpoint should not trigger when value does not change"
        );
    }

    // ---------------------------------------------------------------
    // Max cycles limit
    // ---------------------------------------------------------------

    #[test]
    fn max_cycles_stops_execution() {
        let config = SimConfig { max_cycles: Some(2), ..SimConfig::default() };
        let mut engine = DebuggerEngine::new(
            vec![
                Instruction::ILdi { dst: 0, imm: 1 },
                Instruction::ILdi { dst: 1, imm: 2 },
                Instruction::ILdi { dst: 2, imm: 3 },
                Instruction::Halt,
            ],
            PathBuf::from("test.cqam"),
            config,
        )
        .unwrap();

        // Step 1: ok (cycle 0 -> 1).
        let r1 = engine.step_one();
        assert!(r1.stopped_reason.is_none());

        // Step 2: ok (cycle 1 -> 2).
        let r2 = engine.step_one();
        assert!(r2.stopped_reason.is_none());

        // Step 3: cycle_count == max_cycles (2), should stop.
        let r3 = engine.step_one();
        assert!(
            matches!(r3.stopped_reason, Some(StopReason::MaxCycles)),
            "should report MaxCycles when cycle limit is reached"
        );
        assert!(r3.instruction_executed.is_none(), "no instruction executed when max cycles hit");
    }

    // ---------------------------------------------------------------
    // ECALL interception
    // ---------------------------------------------------------------

    #[test]
    fn ecall_print_int_captured_as_output() {
        let mut engine = make_engine(vec![
            Instruction::ILdi { dst: 0, imm: 77 },
            Instruction::Ecall { proc_id: ProcId::PrintInt },
            Instruction::Halt,
        ]);

        // Step ILdi -- sets R0 = 77.
        engine.step_one();
        assert!(engine.take_output().is_empty(), "no ECALL output yet");

        // Step ECALL PRINT_INT -- should capture "77" as a line of output.
        let result = engine.step_one();
        assert!(result.stopped_reason.is_none(), "ECALL should not stop execution");
        let out = engine.take_output();
        assert_eq!(out.len(), 1, "should have one captured line");
        assert_eq!(out[0].text, "77");
        assert_eq!(out[0].source, crate::ecall::OutputSource::Ecall);
    }

    // The debugger runs ECALL through the VM, so it prints what cqam-run
    // prints: PRINT_STR format specifiers are expanded and PRINT_CHAR
    // output accumulates on one line.
    #[test]
    fn ecall_output_matches_the_vm() {
        let prog = cqam_core::parser::parse_program(
            "ILDI R0, 72\nECALL PRINT_CHAR\nILDI R0, 105\nECALL PRINT_CHAR\n\
             ILDI R0, 10\nECALL PRINT_CHAR\nHALT\n",
        )
        .unwrap();
        let mut engine =
            DebuggerEngine::from_parsed(prog, PathBuf::from("t.cqam"), SimConfig::default())
                .unwrap();
        let mut lines = Vec::new();
        while engine.step_one().stopped_reason.is_none() {
            lines.extend(engine.take_output());
        }
        lines.extend(engine.take_output());
        let texts: Vec<&str> = lines.iter().map(|l| l.text.as_str()).collect();
        assert_eq!(texts, vec!["Hi"]);
    }

    #[test]
    fn ecall_errors_stop_execution() {
        // PRINT_HIST on H8 is a runtime error in the VM.
        let mut engine = make_engine(vec![
            Instruction::ILdi { dst: 0, imm: 8 },
            Instruction::Ecall { proc_id: ProcId::PrintHist },
            Instruction::Halt,
        ]);
        engine.step_one();
        assert!(matches!(engine.step_one().stopped_reason, Some(StopReason::Error(_))));
    }

    #[test]
    fn ecall_advances_pc_and_cycle() {
        let mut engine =
            make_engine(vec![Instruction::Ecall { proc_id: ProcId::PrintInt }, Instruction::Halt]);

        engine.step_one();
        assert_eq!(engine.ctx.pc, 1, "ECALL should advance PC");
        assert_eq!(engine.cycle_count(), 1, "ECALL should increment cycle count");
    }

    // ---------------------------------------------------------------
    // Restart preserves breakpoints/watchpoints
    // ---------------------------------------------------------------

    #[test]
    fn restart_preserves_breakpoints_and_watchpoints() {
        let mut engine = make_engine(vec![Instruction::ILdi { dst: 0, imm: 1 }, Instruction::Halt]);

        engine.breakpoints.add_address(1);
        let wp = watchpoint::Watchpoint::parse("R0").unwrap();
        engine.watchpoints.add(wp);

        // Step to advance state.
        engine.step_one();
        assert_eq!(engine.cycle_count(), 1);

        // Restart.
        engine.restart(parsed(
            vec![Instruction::ILdi { dst: 0, imm: 99 }, Instruction::Halt],
            Vec::new(),
        ));

        assert_eq!(engine.ctx.pc, 0, "PC should reset to 0");
        assert_eq!(engine.cycle_count(), 0, "cycle count should reset to 0");
        assert_eq!(engine.breakpoints.len(), 1, "breakpoints should be preserved");
        assert_eq!(engine.watchpoints.len(), 1, "watchpoints should be preserved");
    }

    // ---------------------------------------------------------------
    // Source line breakpoints
    // ---------------------------------------------------------------

    #[test]
    fn resolve_line_slides_to_next_code_line() {
        let engine = make_engine(vec![
            Instruction::ILdi { dst: 0, imm: 1 },
            Instruction::ILdi { dst: 1, imm: 2 },
            Instruction::Halt,
        ])
        .with_source_lines(vec![3, 6, 7]);

        assert_eq!(engine.resolve_line(3), Some((0, 3)));
        assert_eq!(engine.resolve_line(1), Some((0, 3)), "before first code line");
        assert_eq!(engine.resolve_line(4), Some((1, 6)), "blank/comment line slides forward");
        assert_eq!(engine.resolve_line(7), Some((2, 7)));
        assert_eq!(engine.resolve_line(8), None, "past last code line");
    }

    #[test]
    fn listing_lines_synthesized_without_source() {
        let engine = make_engine(vec![
            Instruction::Label("start".into()),
            Instruction::ILdi { dst: 0, imm: 1 },
            Instruction::Halt,
        ]);
        assert!(engine.synthetic_lines);
        assert_eq!(engine.source_lines, vec![1, 2, 3]);
        assert_eq!(engine.resolve_line(2), Some((1, 2)), "line N is address N-1");
        assert_eq!(engine.resolve_line(4), None);

        let with_src = make_engine(vec![Instruction::Halt]).with_source_lines(vec![9]);
        assert!(!with_src.synthetic_lines);
        assert_eq!(with_src.source_lines, vec![9]);
    }

    #[test]
    fn line_breakpoint_fires() {
        let mut engine = make_engine(vec![
            Instruction::ILdi { dst: 0, imm: 1 },
            Instruction::ILdi { dst: 1, imm: 2 },
            Instruction::Halt,
        ])
        .with_source_lines(vec![2, 4, 5]);

        let (addr, line) = engine.resolve_line(4).unwrap();
        let bp_id = engine.breakpoints.add_line(line, addr, None);

        assert!(engine.step_one().stopped_reason.is_none());
        let r = engine.step_one();
        assert!(matches!(r.stopped_reason, Some(StopReason::Breakpoint(id)) if id == bp_id));
        assert_eq!(engine.ctx.pc, 1);
    }

    #[test]
    fn restart_rebinds_line_breakpoints() {
        let mut engine = make_engine(vec![
            Instruction::ILdi { dst: 0, imm: 1 },
            Instruction::ILdi { dst: 1, imm: 2 },
            Instruction::Halt,
        ])
        .with_source_lines(vec![1, 2, 3]);

        let kept = engine.breakpoints.add_line(2, 1, None);
        let dropped = engine.breakpoints.add_line(3, 2, None);

        // Source edited: an instruction was inserted before line 2 and the
        // file now ends at line 2.
        let unresolved = engine.restart(parsed(
            vec![Instruction::ILdi { dst: 0, imm: 1 }, Instruction::Halt],
            vec![1, 2],
        ));
        assert_eq!(unresolved, vec![dropped]);
        assert!(engine.breakpoints.has_breakpoint_at(1).is_some());
        assert!(engine.breakpoints.get(kept).unwrap().enabled);
        assert!(!engine.breakpoints.get(dropped).unwrap().enabled);
    }

    // ---------------------------------------------------------------
    // Program setup: pragmas, .data, .shared on load and restart
    // ---------------------------------------------------------------

    // .data at CMEM[0] and .shared placed above it with .org: preloading
    // .shared must not overwrite .data.
    const SETUP_SRC: &str = "\
#! qubits 3
#! threads 2
.data
nums:
    .i64 11, 22, 33
.shared
    .org 200
    .i64 7, 8
.code
ILDI R0, 0
ISTR R0, 0
HALT
";

    fn assert_program_setup(engine: &DebuggerEngine) {
        assert_eq!(engine.ctx.config.default_qubits, 3, "qubits pragma applied");
        assert_eq!(engine.ctx.thread_count, 2, "threads pragma applied");
        let cmem = &engine.ctx.cmem;
        assert_eq!((cmem.load(0), cmem.load(1), cmem.load(2)), (11, 22, 33), ".data preloaded");
        assert_eq!((cmem.load(200), cmem.load(201)), (7, 8), ".shared preloaded");
        assert_eq!(engine.ctx.shared_region, Some((200, 2)), "(base, size)");
    }

    #[test]
    fn from_parsed_applies_pragmas_data_and_shared() {
        let prog = cqam_core::parser::parse_program(SETUP_SRC).unwrap();
        let engine =
            DebuggerEngine::from_parsed(prog, PathBuf::from("t.cqam"), SimConfig::default())
                .unwrap();
        assert_program_setup(&engine);
        assert!(!engine.synthetic_lines);
    }

    #[test]
    fn restart_reapplies_pragmas_data_and_shared() {
        let mut engine = make_engine(vec![Instruction::Halt]);
        engine.restart(cqam_core::parser::parse_program(SETUP_SRC).unwrap());
        assert_program_setup(&engine);

        // Running clobbers CMEM[0]; restarting must restore the .data value.
        engine.step_one();
        engine.step_one();
        assert_eq!(engine.ctx.cmem.load(0), 0);
        engine.restart(cqam_core::parser::parse_program(SETUP_SRC).unwrap());
        assert_program_setup(&engine);
    }

    /// Stepping thread 0 through an atomic section: its HATME ends its turn
    /// before waiting, so the worker takes its turn and the step completes.
    #[test]
    fn stepping_through_an_atomic_section_lets_the_other_threads_take_turns() {
        let src = "#! threads 2\n.shared\nsum:\n.i64 0\n.code\nhfork\nitid r2\nhatms\n\
                   ildm r5, @sum\niadd r5, r5, r2\niinc r5, r5\nistr r5, @sum\nhatme\n\
                   ildm r6, @sum\nhmerge\nhalt\n";
        let prog = cqam_core::parser::parse_program(src).unwrap();
        let mut engine =
            DebuggerEngine::from_parsed(prog, PathBuf::from("t.cqam"), SimConfig::default())
                .unwrap();
        engine.set_workers_running(true);
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        loop {
            let result = engine.step_one();
            match result.stopped_reason {
                Some(StopReason::Halted) => break,
                None => {}
                Some(other) => panic!("stopped: {:?}", other),
            }
            if let Some(waiting) = result.waiting {
                assert!(std::time::Instant::now() < deadline, "still {}", waiting);
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        // Threads 0 and 1 added 1 and 2; after HATME both read the sum.
        assert_eq!(engine.ctx.iregs.get(6).unwrap(), 3);
    }

    #[test]
    fn cli_qubits_override_pragma() {
        let config = SimConfig { default_qubits: Some(5), ..SimConfig::default() };
        let prog = cqam_core::parser::parse_program(SETUP_SRC).unwrap();
        let engine = DebuggerEngine::from_parsed(prog, PathBuf::from("t.cqam"), config).unwrap();
        assert_eq!(engine.ctx.config.default_qubits, 5);
    }

    #[test]
    fn restart_without_source_resynthesizes_listing_lines() {
        let mut engine = make_engine(vec![Instruction::Halt]).with_source_lines(vec![5]);
        assert!(!engine.synthetic_lines);

        engine.restart(parsed(vec![Instruction::Nop, Instruction::Halt], Vec::new()));
        assert!(engine.synthetic_lines);
        assert_eq!(engine.source_lines, vec![1, 2]);
    }

    #[test]
    fn restart_rebinds_label_breakpoints_by_name() {
        let src = |pad: &str| format!("{}LABEL: target\nILDI R0, 1\nHALT\n", pad);
        let mut engine = DebuggerEngine::from_parsed(
            cqam_core::parser::parse_program(&src("")).unwrap(),
            PathBuf::from("t.cqam"),
            SimConfig::default(),
        )
        .unwrap();
        let addr = engine.ctx.labels["target"];
        let id = engine.breakpoints.add_label("target".into(), addr, None);

        // Two instructions inserted before the label move it.
        let unresolved = engine
            .restart(cqam_core::parser::parse_program(&src("ILDI R1, 0\nILDI R2, 0\n")).unwrap());
        assert!(unresolved.is_empty());
        assert!(engine.breakpoints.has_breakpoint_at(addr + 2).is_some());

        // The label is gone: the breakpoint is disabled and reported.
        let unresolved =
            engine.restart(cqam_core::parser::parse_program("ILDI R0, 1\nHALT\n").unwrap());
        assert_eq!(unresolved, vec![id]);
        assert!(!engine.breakpoints.get(id).unwrap().enabled);
    }

    // ---------------------------------------------------------------
    // Backend settings: representation, noise, seed
    // ---------------------------------------------------------------

    // Bell pair from gates (noise models act after each gate).
    const BELL_SRC: &str = "#! qubits 2\nILDI R1, 1\nQPREP Q0, ZERO\n\
                            QHADM Q0, Q0, R1\nQCNOT Q0, Q0, R0, R1\nHALT\n";

    fn bell_engine(config: SimConfig) -> DebuggerEngine {
        let prog = cqam_core::parser::parse_program(BELL_SRC).unwrap();
        DebuggerEngine::from_parsed(prog, PathBuf::from("t.cqam"), config).unwrap()
    }

    fn run_to_halt(engine: &mut DebuggerEngine) {
        while engine.step_one().stopped_reason.is_none() {}
    }

    fn q0_is_pure(engine: &DebuggerEngine) -> bool {
        let handle = engine.ctx.qregs[0].expect("Q0 allocated");
        engine.backend.is_pure(handle).unwrap()
    }

    fn q0_purity(engine: &DebuggerEngine) -> f64 {
        let handle = engine.ctx.qregs[0].expect("Q0 allocated");
        engine.backend.purity(handle).unwrap()
    }

    #[test]
    fn default_backend_is_noiseless_statevector() {
        let mut engine = bell_engine(SimConfig::default());
        let info = engine.backend_info();
        assert!(!info.density_matrix && info.noise.is_none());
        assert_eq!(info.short_label(), "SV");
        run_to_halt(&mut engine);
        assert!(q0_is_pure(&engine));
    }

    #[test]
    fn density_matrix_backend_from_config() {
        let config = SimConfig { force_density_matrix: true, ..SimConfig::default() };
        let mut engine = bell_engine(config);
        assert_eq!(engine.backend_info().short_label(), "DM");
        run_to_halt(&mut engine);
        assert!(!q0_is_pure(&engine), "registers are density matrices");
        assert!((q0_purity(&engine) - 1.0).abs() < 1e-9, "but still pure without noise");
    }

    #[test]
    fn the_automatic_noise_method_is_cqam_runs() {
        // An 11-qubit register: a density matrix for one run, trajectories
        // for shots, as cqam-run chooses.
        let method = |shots| {
            let config = SimConfig {
                noise_model: Some("superconducting".into()),
                default_qubits: Some(11),
                shots,
                ..SimConfig::default()
            };
            bell_engine(config).backend_info().noise.unwrap().method
        };
        assert_eq!(method(None), NoiseMethod::DensityMatrix);
        assert_eq!(method(Some(100)), NoiseMethod::Trajectory);
    }

    #[test]
    fn noise_profile_decoheres_state() {
        let config =
            SimConfig { noise_model: Some("superconducting".into()), ..SimConfig::default() };
        let mut engine = bell_engine(config);
        let info = engine.backend_info();
        let noise = info.noise.as_ref().unwrap();
        assert_eq!(noise.method, NoiseMethod::DensityMatrix, "auto: small register");
        assert!(noise.auto_method && info.density_matrix);
        run_to_halt(&mut engine);
        assert!(q0_purity(&engine) < 1.0 - 1e-9, "noise lowers purity");
    }

    #[test]
    fn trajectory_noise_keeps_statevectors_and_replays_with_seed() {
        let config = SimConfig {
            noise_model: Some("neutral-atom".into()),
            noise_method: Some("trajectory".into()),
            rng_seed: Some(7),
            ..SimConfig::default()
        };
        let mut engine = bell_engine(config);
        let info = engine.backend_info();
        assert!(!info.density_matrix);
        assert_eq!(info.short_label(), "SV noise=neutral-atom/traj");
        run_to_halt(&mut engine);
        assert!(q0_is_pure(&engine));
        let probs =
            |e: &DebuggerEngine| e.backend.diagonal_probabilities(e.ctx.qregs[0].unwrap()).unwrap();
        let first = probs(&engine);

        engine.restart(cqam_core::parser::parse_program(BELL_SRC).unwrap());
        run_to_halt(&mut engine);
        assert_eq!(probs(&engine), first, "same seed, same trajectory");
    }

    #[test]
    fn session_seed_survives_restart() {
        let mut engine = bell_engine(SimConfig::default());
        let seed = engine.backend_info().seed;
        engine.restart(cqam_core::parser::parse_program(BELL_SRC).unwrap());
        assert_eq!(engine.backend_info().seed, seed);
        engine.set_seed(42);
        assert_eq!(engine.backend_info().seed, 42);
    }

    #[test]
    fn backend_setters_apply_on_restart() {
        let mut engine = bell_engine(SimConfig::default());
        engine.set_density_matrix(true);
        engine.set_noise(Some("trapped-ion")).unwrap();
        engine.set_noise_method(Some(NoiseMethod::Trajectory));
        assert!(engine.set_noise(Some("bogus")).is_err());
        assert_eq!(engine.sim_config.noise_profile(), Some("trapped-ion"), "failed set keeps old");

        engine.restart(cqam_core::parser::parse_program(BELL_SRC).unwrap());
        let info = engine.backend_info();
        assert!(info.density_matrix && info.forced_density_matrix);
        assert_eq!(info.noise.unwrap().method, NoiseMethod::Trajectory);

        engine.set_noise(None).unwrap();
        engine.set_noise_method(None);
        assert!(engine.backend_info().noise.is_none());
    }

    #[test]
    fn invalid_noise_config_is_rejected() {
        let bad_model = SimConfig { noise_model: Some("bogus".into()), ..SimConfig::default() };
        assert!(DebuggerEngine::new(vec![Instruction::Halt], "t".into(), bad_model).is_err());
        let bad_method = SimConfig { noise_method: Some("exact".into()), ..SimConfig::default() };
        assert!(DebuggerEngine::new(vec![Instruction::Halt], "t".into(), bad_method).is_err());
    }

    #[test]
    fn large_density_matrix_warns() {
        let prog = cqam_core::parser::parse_program("#! qubits 13\nHALT\n").unwrap();
        let config = SimConfig { force_density_matrix: true, ..SimConfig::default() };
        let engine = DebuggerEngine::from_parsed(prog, PathBuf::from("t.cqam"), config).unwrap();
        let warning = engine.density_matrix_warning().unwrap();
        assert!(warning.contains("13-qubit") && warning.contains("1.0 GiB"), "{}", warning);
        assert!(bell_engine(SimConfig::default()).density_matrix_warning().is_none());
    }

    fn noisy_bell() -> DebuggerEngine {
        bell_engine(SimConfig {
            noise_model: Some("superconducting".into()),
            noise_method: Some("density-matrix".into()),
            ..SimConfig::default()
        })
    }

    fn run_until_stop(engine: &mut DebuggerEngine) -> StopReason {
        loop {
            if let Some(reason) = engine.step_one().stopped_reason {
                return reason;
            }
        }
    }

    const QCNOT_TRAP: UnhandledTrap =
        UnhandledTrap { trap: MaskableTrap::QuantumError, pc: 3, thread_id: 0 };

    // With noise, purity drops below the default fidelity threshold (0.95)
    // at the QCNOT. The default policy pauses there; resuming halts exactly
    // where cqam-run halts, and the run matches cqam-run.
    #[test]
    fn unhandled_trap_pauses_then_halts_like_cqam_run() {
        let mut engine = noisy_bell();
        assert_eq!(engine.ctx.config.min_purity, 0.95, "cqam-run's default threshold");
        assert_eq!(run_until_stop(&mut engine), StopReason::TrapStop(QCNOT_TRAP));
        assert_eq!(engine.pending_trap(), Some(&QCNOT_TRAP));
        assert!(!engine.ctx.psw.trap_halt);

        assert_eq!(run_until_stop(&mut engine), StopReason::TrapHalt(QCNOT_TRAP));
        assert!(engine.ctx.psw.trap_halt);
        assert_eq!(engine.ctx.pc, 4, "halted after the QCNOT, before HALT");
        assert_eq!(engine.ctx.unhandled_traps, vec![QCNOT_TRAP]);
        assert!(engine.divergence.is_empty());
        assert!(engine.take_worker_traps().is_empty(), "thread 0's trap is a stop reason");
    }

    #[test]
    fn halt_policy_halts_at_once() {
        let mut engine = noisy_bell();
        engine.trap_policies.set(&MaskableTrap::QuantumError, TrapPolicy::Halt);
        assert_eq!(run_until_stop(&mut engine), StopReason::TrapHalt(QCNOT_TRAP));
        assert!(engine.divergence.is_empty());
    }

    // `ignore`, chosen up front or while paused at the trap, runs past it and
    // records the departure from cqam-run; restart clears it.
    #[test]
    fn ignored_traps_run_on_and_are_recorded_as_divergence() {
        let mut engine = noisy_bell();
        engine.trap_policies.set(&MaskableTrap::QuantumError, TrapPolicy::Ignore);
        assert_eq!(run_until_stop(&mut engine), StopReason::Halted);
        assert!(engine.ctx.unhandled_traps.is_empty());
        assert_eq!(engine.divergence.ignored_traps, vec![(QCNOT_TRAP, 1)]);
        assert!(engine.divergence.describe()[0].contains("cqam-run halts there"));

        let mut engine = noisy_bell();
        assert!(matches!(run_until_stop(&mut engine), StopReason::TrapStop(_)));
        engine.trap_policies.set(&MaskableTrap::QuantumError, TrapPolicy::Ignore);
        assert_eq!(run_until_stop(&mut engine), StopReason::Halted);
        assert_eq!(engine.divergence.ignored_traps.len(), 1);

        let parsed = cqam_core::parser::parse_program(BELL_SRC).unwrap();
        engine.restart(parsed);
        assert!(engine.divergence.is_empty());
        assert!(engine.pending_trap().is_none());
    }

    // Lowering the threshold before running matches cqam-run run with that
    // threshold; changing it mid-run is a divergence.
    #[test]
    fn fidelity_threshold_changes() {
        let mut engine = noisy_bell();
        engine.set_fidelity_threshold(0.0);
        assert_eq!(run_until_stop(&mut engine), StopReason::Halted);
        assert!(engine.divergence.is_empty());

        let mut engine = noisy_bell();
        engine.step_one();
        engine.set_fidelity_threshold(0.0);
        assert_eq!(run_until_stop(&mut engine), StopReason::Halted);
        assert_eq!(engine.divergence.threshold_changes, vec![(0.95, 0.0, 1)]);
        // The setting survives a restart, which matches cqam-run again.
        let parsed = cqam_core::parser::parse_program(BELL_SRC).unwrap();
        engine.restart(parsed);
        assert_eq!(engine.ctx.config.min_purity, 0.0);
        assert!(engine.divergence.is_empty());
    }

    #[test]
    fn shots_are_noted_as_not_replayed() {
        let engine = bell_engine(SimConfig { shots: Some(100), ..SimConfig::default() });
        assert!(engine.shots_note().unwrap().contains("shots (100)"));
        assert!(bell_engine(SimConfig::default()).shots_note().is_none());
    }

    #[test]
    fn cycle_limit_and_density_matrix_limit() {
        let mut engine = bell_engine(SimConfig::default());
        assert_eq!(engine.max_cycles(), crate::simconfig::DEFAULT_MAX_CYCLES);
        engine.set_max_cycles(2);
        assert_eq!(run_until_stop(&mut engine), StopReason::MaxCycles);
        engine.set_max_cycles(100);
        assert_eq!(run_until_stop(&mut engine), StopReason::Halted, "raising the limit resumes");

        // 2 qubits as a density matrix is 256 bytes; a 0.0000001 GiB (107 B)
        // limit refuses it, as cqam-run would.
        let mut engine =
            bell_engine(SimConfig { force_density_matrix: true, ..SimConfig::default() });
        engine.set_density_matrix_limit_gib(1e-7);
        assert!(engine.density_matrix_warning().unwrap().contains("over the"));
        match run_until_stop(&mut engine) {
            StopReason::Error(e) => assert!(e.contains("2-qubit density matrix"), "{}", e),
            other => panic!("expected the limit to refuse QPREP, got {:?}", other),
        }
        engine.set_density_matrix_limit_gib(0.0);
        assert_eq!(engine.backend_info().density_matrix_limit, None);
    }

    // A worker thread's unhandled trap halts that worker (as in cqam-run)
    // and is reported once, after HMERGE.
    #[test]
    fn worker_traps_are_reported_after_hmerge() {
        let src = "ILDI R1, 2\nHFORK\nITID R0\nISUB R2, R0, R1\nIDIV R3, R1, R2\nHMERGE\nHALT\n";
        let prog = cqam_core::parser::parse_program(src).unwrap();
        let config = SimConfig { default_threads: Some(3), ..SimConfig::default() };
        let mut engine =
            DebuggerEngine::from_parsed(prog, PathBuf::from("t.cqam"), config).unwrap();
        engine.step_one();
        engine.step_one();
        assert_eq!(engine.parallel_region(), Some(3));
        assert_eq!(run_until_stop(&mut engine), StopReason::Halted);
        assert_eq!(engine.parallel_region(), None);
        assert_eq!(
            engine.take_worker_traps(),
            vec![UnhandledTrap { trap: MaskableTrap::Arithmetic, pc: 4, thread_id: 2 }]
        );
        assert!(engine.take_worker_traps().is_empty(), "reported once");
    }

    // HFORK workers print through the same capture as thread 0, so their
    // output reaches the OUTPUT pane instead of the terminal the TUI owns.
    #[test]
    fn hfork_worker_output_is_captured() {
        let prog = cqam_core::parser::parse_program(
            "#! threads 3\nHFORK\nITID R0\nECALL PRINT_INT\nHMERGE\nHALT\n",
        )
        .unwrap();
        let mut engine =
            DebuggerEngine::from_parsed(prog, PathBuf::from("t.cqam"), SimConfig::default())
                .unwrap();
        let mut lines = Vec::new();
        loop {
            let stop = engine.step_one().stopped_reason;
            lines.extend(engine.take_output());
            match stop {
                None => {}
                Some(StopReason::Halted) => break,
                Some(other) => panic!("unexpected stop: {:?}", other),
            }
        }
        let mut texts: Vec<String> = lines.into_iter().map(|l| l.text).collect();
        texts.sort();
        assert_eq!(texts, vec!["0", "1", "2"]);
    }

    // The profile files shipped in examples/noise_profiles load as-is.
    #[test]
    fn example_noise_profile_files_load() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../examples/noise_profiles");
        let mut loaded = 0;
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|e| e == "toml") {
                let mut engine = bell_engine(SimConfig::default());
                engine
                    .set_noise(Some(path.to_str().unwrap()))
                    .unwrap_or_else(|e| panic!("{}: {}", path.display(), e));
                loaded += 1;
            }
        }
        assert!(loaded > 0, "no profile files found in {}", dir);
    }
}
