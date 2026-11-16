//! Debugger engine: owns the VM execution context and provides instrumented
//! single-step execution with breakpoint, watchpoint, and snapshot support.

pub mod breakpoint;
pub mod condition;
pub mod snapshot;
pub mod watchpoint;

use std::path::PathBuf;

use cqam_core::instruction::Instruction;
use cqam_core::parser::{DataSection, ParsedProgram, ProgramMetadata, SharedSection};
use cqam_core::quantum_backend::QuantumBackend;
use cqam_vm::context::ExecutionContext;
use cqam_vm::fork::ForkManager;
use cqam_vm::isr::{self, MaskableTrap, Trap};
use cqam_sim::backend::SimulationBackend;
use crate::ecall::EcallInterceptor;
use crate::engine::breakpoint::BreakpointTable;
use crate::engine::snapshot::RegisterSnapshot;
use crate::engine::watchpoint::WatchpointTable;
use crate::simconfig::SimConfig;

/// Result of a single step in the debugger engine.
#[derive(Debug, Clone)]
pub struct StepResult {
    /// Why execution stopped after this step (if it did).
    pub stopped_reason: Option<StopReason>,
    /// The instruction that was executed (if any).
    #[allow(dead_code)]
    pub instruction_executed: Option<Instruction>,
}

/// Reason execution paused.
#[derive(Debug, Clone)]
pub enum StopReason {
    /// A breakpoint fired. Contains the breakpoint ID.
    Breakpoint(usize),
    /// A watchpoint triggered. Contains the register name(s).
    Watchpoint(Vec<String>),
    /// The program halted (HALT instruction or trap_halt).
    Halted,
    /// An error occurred.
    Error(String),
    /// PC went out of bounds.
    EndOfProgram,
    /// Max cycles exceeded.
    MaxCycles,
}

/// Find the first instruction whose source line is `line` or later.
/// Returns `(address, actual_line)`.
fn resolve_line_in(source_lines: &[usize], line: usize) -> Option<(usize, usize)> {
    // Source lines are strictly increasing in program order.
    source_lines
        .iter()
        .position(|&l| l >= line)
        .map(|addr| (addr, source_lines[addr]))
}

/// Build a fresh execution context for `program`, set up the way the
/// cqam-run runner does it: preload `.data` and `.shared` into CMEM and apply
/// the VM config (CLI > pragma > default).
fn init_context(
    program: Vec<Instruction>,
    sim_config: &SimConfig,
    metadata: &ProgramMetadata,
    data: Option<&DataSection>,
    shared: Option<&SharedSection>,
) -> ExecutionContext {
    let mut ctx = ExecutionContext::new(program);

    // Pre-load .data section into CMEM.
    if let Some(ds) = data {
        if !ds.cells.is_empty() {
            ctx.cmem.load_data(&ds.cells);
        }
    }

    // Pre-load .shared section into CMEM at its base address.
    if let Some(sh) = shared {
        if !sh.cells.is_empty() {
            for (i, &val) in sh.cells.iter().enumerate() {
                ctx.cmem.store((sh.base as usize + i) as u16, val);
            }
            // VM convention: (base, size).
            ctx.shared_region = Some((sh.base, sh.cells.len() as u16));
        }
    }

    let vm_config = sim_config.to_vm_config(metadata);
    ctx.thread_count = vm_config.default_threads;
    ctx.bell_pair_budget = vm_config.bell_pair_budget;
    ctx.config = vm_config;
    ctx
}

/// Create a simulation backend matching `sim_config`.
fn init_backend(sim_config: &SimConfig) -> SimulationBackend {
    let mut backend = SimulationBackend::new();
    backend.set_force_density_matrix(sim_config.force_density_matrix);
    if let Some(seed) = sim_config.rng_seed {
        backend.set_rng_seed(seed);
    }
    backend
}

/// The debugger engine: wraps the VM with debugging instrumentation.
pub struct DebuggerEngine {
    /// The VM execution context.
    pub ctx: ExecutionContext,
    /// Fork manager for HFORK/HMERGE.
    pub fork_mgr: ForkManager,
    /// Quantum simulation backend.
    pub backend: SimulationBackend,
    /// Breakpoint table.
    pub breakpoints: BreakpointTable,
    /// Watchpoint table.
    pub watchpoints: WatchpointTable,
    /// Previous register snapshot for change detection.
    pub prev_snapshot: RegisterSnapshot,
    /// Instruction cycle count.
    pub cycle_count: usize,
    /// Maximum allowed cycles.
    pub max_cycles: usize,
    /// Whether ISR dispatch is enabled.
    pub enable_interrupts: bool,
    /// ECALL output interceptor.
    pub ecall_interceptor: EcallInterceptor,
    /// Path to the loaded program file.
    pub program_path: PathBuf,
    /// Simulator configuration.
    pub sim_config: SimConfig,
    /// Program metadata (pragmas) stored for restart.
    pub metadata: ProgramMetadata,
    /// 1-based line of each program instruction (same length as the
    /// program). Real source lines when available, otherwise synthesized
    /// listing lines (see `synthetic_lines`).
    pub source_lines: Vec<usize>,
    /// True when the program has no source line information (e.g. it was
    /// loaded from a `.cqb` binary) and `source_lines` holds listing lines:
    /// line N is the Nth program entry, i.e. address N-1.
    pub synthetic_lines: bool,
}

impl DebuggerEngine {
    /// Create a new debugger engine from a program and configuration.
    #[allow(dead_code)] // Library API; the binary uses `from_parsed`.
    pub fn new(
        program: Vec<Instruction>,
        program_path: PathBuf,
        sim_config: SimConfig,
    ) -> Self {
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
    pub fn from_parsed(parsed: ParsedProgram, program_path: PathBuf, sim_config: SimConfig) -> Self {
        let mut engine = Self::build(
            parsed.instructions,
            program_path,
            sim_config,
            &parsed.metadata,
            Some(&parsed.data_section),
            Some(&parsed.shared_section),
        );
        engine.set_source_lines(parsed.source_lines);
        engine
    }

    /// Create a new debugger engine with full program metadata and data section.
    ///
    /// Applies pragma qubits from metadata (if no CLI override in sim_config),
    /// and pre-loads the `.data` section into CMEM.
    #[allow(dead_code)] // Library API; the binary uses `from_parsed`.
    pub fn new_with_metadata(
        program: Vec<Instruction>,
        program_path: PathBuf,
        sim_config: SimConfig,
        metadata: &ProgramMetadata,
        data: Option<&DataSection>,
    ) -> Self {
        Self::build(program, program_path, sim_config, metadata, data, None)
    }

    fn build(
        program: Vec<Instruction>,
        program_path: PathBuf,
        sim_config: SimConfig,
        metadata: &ProgramMetadata,
        data: Option<&DataSection>,
        shared: Option<&SharedSection>,
    ) -> Self {
        let ctx = init_context(program, &sim_config, metadata, data, shared);
        let backend = init_backend(&sim_config);
        let max_cycles = sim_config.max_cycles.unwrap_or(100_000);
        let enable_interrupts = sim_config.enable_interrupts.unwrap_or(true);

        let prev_snapshot = RegisterSnapshot::capture(&ctx);

        let mut engine = Self {
            ctx,
            fork_mgr: ForkManager::new(),
            backend,
            breakpoints: BreakpointTable::new(),
            watchpoints: WatchpointTable::new(),
            prev_snapshot,
            cycle_count: 0,
            max_cycles,
            enable_interrupts,
            ecall_interceptor: EcallInterceptor::new(),
            program_path,
            sim_config,
            metadata: metadata.clone(),
            source_lines: Vec::new(),
            synthetic_lines: true,
        };
        engine.set_source_lines(Vec::new());
        engine
    }

    /// Test helper: attach a source line table (see `set_source_lines`).
    #[cfg(test)]
    pub fn with_source_lines(mut self, source_lines: Vec<usize>) -> Self {
        self.set_source_lines(source_lines);
        self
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

    /// Resolve a 1-based source line to the first instruction on or after it.
    ///
    /// Returns `(address, actual_line)`, or `None` if no code exists at or
    /// after `line`.
    pub fn resolve_line(&self, line: usize) -> Option<(usize, usize)> {
        resolve_line_in(&self.source_lines, line)
    }

    /// Execute a single instruction with full debugger instrumentation.
    pub fn step_one(&mut self) -> StepResult {
        // 1. Check PC bounds.
        if self.ctx.pc >= self.ctx.program.len() {
            return StepResult {
                stopped_reason: Some(StopReason::EndOfProgram),
                instruction_executed: None,
            };
        }

        // 2. Check max cycles.
        if self.cycle_count >= self.max_cycles {
            return StepResult {
                stopped_reason: Some(StopReason::MaxCycles),
                instruction_executed: None,
            };
        }

        // 3. Snapshot registers for change detection.
        self.prev_snapshot = RegisterSnapshot::capture(&self.ctx);

        // 4. Clone instruction at current PC.
        let instr = self.ctx.program[self.ctx.pc].clone();

        // 5. Check breakpoints (address, class, conditional).
        let bp_hits = self.breakpoints.check(self.ctx.pc, &instr);
        for &bp_id in &bp_hits {
            let should_fire = if let Some(bp) = self.breakpoints.get(bp_id) {
                match &bp.condition {
                    Some(cond) => cond.evaluate(&self.ctx),
                    None => true,
                }
            } else {
                false
            };
            if should_fire {
                self.breakpoints.record_hit(bp_id);
                return StepResult {
                    stopped_reason: Some(StopReason::Breakpoint(bp_id)),
                    instruction_executed: None,
                };
            }
        }

        // 6. Handle ECALL interception.
        if let Instruction::Ecall { .. } = &instr {
            self.ecall_interceptor
                .handle_ecall(&mut self.ctx, self.cycle_count);
            self.cycle_count += 1;

            // Check watchpoints after ECALL.
            let triggered = self.watchpoints.check(&self.prev_snapshot, &self.ctx);
            if !triggered.is_empty() {
                return StepResult {
                    stopped_reason: Some(StopReason::Watchpoint(triggered)),
                    instruction_executed: Some(instr),
                };
            }

            return StepResult {
                stopped_reason: None,
                instruction_executed: Some(instr),
            };
        }

        // 7. Normal execution path: delegate to execute_instruction.
        if let Err(e) = cqam_vm::executor::execute_instruction(
            &mut self.ctx,
            &instr,
            &mut self.fork_mgr,
            &mut self.backend,
        ) {
            return StepResult {
                stopped_reason: Some(StopReason::Error(format!("{}", e))),
                instruction_executed: Some(instr),
            };
        }

        self.cycle_count += 1;

        // 8. Dispatch pending traps (mirrors cqam-run runner logic).
        self.dispatch_pending_traps();

        // 9. Check for halt.
        if self.ctx.psw.trap_halt {
            return StepResult {
                stopped_reason: Some(StopReason::Halted),
                instruction_executed: Some(instr),
            };
        }

        // 10. Check watchpoints.
        let triggered = self.watchpoints.check(&self.prev_snapshot, &self.ctx);
        if !triggered.is_empty() {
            return StepResult {
                stopped_reason: Some(StopReason::Watchpoint(triggered)),
                instruction_executed: Some(instr),
            };
        }

        StepResult {
            stopped_reason: None,
            instruction_executed: Some(instr),
        }
    }

    /// Dispatch pending maskable traps through the ISR table.
    ///
    /// Mirrors the trap dispatch logic in cqam-run/src/runner.rs.
    fn dispatch_pending_traps(&mut self) {
        if self.ctx.psw.trap_arith {
            let trap = Trap::Maskable(MaskableTrap::Arithmetic);
            let handler = self.ctx.isr_table.get_handler(&trap);
            self.ctx.psw.trap_arith = false;
            isr::handle_trap(trap, &mut self.ctx, handler, self.enable_interrupts);
        }

        if self.ctx.psw.int_quantum_err {
            let trap = Trap::Maskable(MaskableTrap::QuantumError);
            let handler = self.ctx.isr_table.get_handler(&trap);
            self.ctx.psw.int_quantum_err = false;
            isr::handle_trap(trap, &mut self.ctx, handler, self.enable_interrupts);
        }

        if self.ctx.psw.int_sync_fail {
            let trap = Trap::Maskable(MaskableTrap::SyncFailure);
            let handler = self.ctx.isr_table.get_handler(&trap);
            self.ctx.psw.int_sync_fail = false;
            isr::handle_trap(trap, &mut self.ctx, handler, self.enable_interrupts);
        }
    }

    /// Reset the VM to initial state with a freshly reloaded program,
    /// re-applying its pragmas and re-preloading its `.data` and `.shared`
    /// sections.
    ///
    /// Keeps breakpoints and watchpoints across restarts. Line breakpoints are
    /// re-resolved against the new source lines so they follow source edits;
    /// the IDs of any that no longer map to code are disabled and returned.
    pub fn restart(&mut self, parsed: ParsedProgram) -> Vec<usize> {
        self.ctx = init_context(
            parsed.instructions,
            &self.sim_config,
            &parsed.metadata,
            Some(&parsed.data_section),
            Some(&parsed.shared_section),
        );
        self.metadata = parsed.metadata;
        self.fork_mgr = ForkManager::new();
        self.backend = init_backend(&self.sim_config);
        self.prev_snapshot = RegisterSnapshot::capture(&self.ctx);
        self.cycle_count = 0;
        self.ecall_interceptor.clear();
        self.set_source_lines(parsed.source_lines);
        // Breakpoints and watchpoints are preserved across restarts.
        self.rebind_line_breakpoints()
    }

    /// Re-resolve line breakpoints against the current `source_lines`.
    /// Returns the IDs of breakpoints that were disabled because their line
    /// no longer has code.
    pub fn rebind_line_breakpoints(&mut self) -> Vec<usize> {
        let source_lines = &self.source_lines;
        self.breakpoints
            .rebind_lines(|line| resolve_line_in(source_lines, line))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cqam_core::instruction::Instruction;
    use cqam_core::instruction::ProcId;
    use std::path::PathBuf;

    /// Helper: create a DebuggerEngine from a program slice with default config.
    fn make_engine(program: Vec<Instruction>) -> DebuggerEngine {
        DebuggerEngine::new(program, PathBuf::from("test.cqam"), SimConfig::default())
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
        }
    }

    // ---------------------------------------------------------------
    // Construction
    // ---------------------------------------------------------------

    #[test]
    fn new_engine_initial_state() {
        let engine = make_engine(vec![
            Instruction::ILdi { dst: 0, imm: 42 },
            Instruction::Halt,
        ]);
        assert_eq!(engine.ctx.pc, 0, "PC should start at 0");
        assert_eq!(engine.cycle_count, 0, "cycle count should start at 0");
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
        assert_eq!(engine.cycle_count, 1, "cycle count should be 1");

        let r2 = engine.step_one();
        assert!(r2.stopped_reason.is_none(), "second step should not stop");
        assert_eq!(engine.ctx.pc, 2, "PC should advance to 2");
        assert_eq!(engine.cycle_count, 2, "cycle count should be 2");
    }

    #[test]
    fn step_ildi_sets_register_value() {
        let mut engine = make_engine(vec![
            Instruction::ILdi { dst: 3, imm: 99 },
            Instruction::Halt,
        ]);
        engine.step_one();
        assert_eq!(engine.ctx.iregs.regs[3], 99, "R3 should contain the loaded immediate");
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
        assert!(result.instruction_executed.is_some(), "should still report the executed instruction");
    }

    // ---------------------------------------------------------------
    // End-of-program detection
    // ---------------------------------------------------------------

    #[test]
    fn end_of_program_when_pc_past_end() {
        let mut engine = make_engine(vec![
            Instruction::ILdi { dst: 0, imm: 1 },
        ]);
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
        assert!(
            r2.stopped_reason.is_none(),
            "disabled breakpoint should not fire"
        );
    }

    #[test]
    fn breakpoint_hit_count_increments() {
        let mut engine = make_engine(vec![
            Instruction::ILdi { dst: 0, imm: 0 },
            Instruction::Halt,
        ]);

        let bp_id = engine.breakpoints.add_address(0);

        // First hit.
        let r = engine.step_one();
        assert!(matches!(r.stopped_reason, Some(StopReason::Breakpoint(_))));
        assert_eq!(engine.breakpoints.get(bp_id).unwrap().hit_count, 1);
    }

    // ---------------------------------------------------------------
    // Watchpoint triggering
    // ---------------------------------------------------------------

    #[test]
    fn watchpoint_triggers_on_register_change() {
        let mut engine = make_engine(vec![
            Instruction::ILdi { dst: 0, imm: 42 },
            Instruction::Halt,
        ]);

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
        let mut config = SimConfig::default();
        config.max_cycles = Some(2);
        let mut engine = DebuggerEngine::new(
            vec![
                Instruction::ILdi { dst: 0, imm: 1 },
                Instruction::ILdi { dst: 1, imm: 2 },
                Instruction::ILdi { dst: 2, imm: 3 },
                Instruction::Halt,
            ],
            PathBuf::from("test.cqam"),
            config,
        );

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
    fn ecall_print_int_captured_in_interceptor() {
        let mut engine = make_engine(vec![
            Instruction::ILdi { dst: 0, imm: 77 },
            Instruction::Ecall { proc_id: ProcId::PrintInt },
            Instruction::Halt,
        ]);

        // Step ILdi -- sets R0 = 77.
        engine.step_one();
        assert!(engine.ecall_interceptor.buffer.is_empty(), "no ECALL output yet");

        // Step ECALL PRINT_INT -- should capture "77" in interceptor.
        let result = engine.step_one();
        assert!(result.stopped_reason.is_none(), "ECALL should not stop execution");
        assert_eq!(engine.ecall_interceptor.buffer.len(), 1, "should have one captured line");
        assert_eq!(engine.ecall_interceptor.buffer[0].text, "77");
        assert_eq!(engine.ecall_interceptor.buffer[0].source, crate::ecall::OutputSource::Ecall);
    }

    #[test]
    fn ecall_advances_pc_and_cycle() {
        let mut engine = make_engine(vec![
            Instruction::Ecall { proc_id: ProcId::PrintInt },
            Instruction::Halt,
        ]);

        engine.step_one();
        assert_eq!(engine.ctx.pc, 1, "ECALL should advance PC");
        assert_eq!(engine.cycle_count, 1, "ECALL should increment cycle count");
    }

    // ---------------------------------------------------------------
    // Restart preserves breakpoints/watchpoints
    // ---------------------------------------------------------------

    #[test]
    fn restart_preserves_breakpoints_and_watchpoints() {
        let mut engine = make_engine(vec![
            Instruction::ILdi { dst: 0, imm: 1 },
            Instruction::Halt,
        ]);

        engine.breakpoints.add_address(1);
        let wp = watchpoint::Watchpoint::parse("R0").unwrap();
        engine.watchpoints.add(wp);

        // Step to advance state.
        engine.step_one();
        assert_eq!(engine.cycle_count, 1);

        // Restart.
        engine.restart(parsed(
            vec![
                Instruction::ILdi { dst: 0, imm: 99 },
                Instruction::Halt,
            ],
            Vec::new(),
        ));

        assert_eq!(engine.ctx.pc, 0, "PC should reset to 0");
        assert_eq!(engine.cycle_count, 0, "cycle count should reset to 0");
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
            DebuggerEngine::from_parsed(prog, PathBuf::from("t.cqam"), SimConfig::default());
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

    #[test]
    fn cli_qubits_override_pragma() {
        let mut config = SimConfig::default();
        config.default_qubits = Some(5);
        let prog = cqam_core::parser::parse_program(SETUP_SRC).unwrap();
        let engine = DebuggerEngine::from_parsed(prog, PathBuf::from("t.cqam"), config);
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
}
