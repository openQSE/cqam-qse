//! Execution context for the CQAM virtual machine.
//!
//! `ExecutionContext` holds the complete machine state: program counter, all
//! register files (integer, float, complex, hybrid, quantum), classical and
//! quantum memory, call stack, program status word, ISR table, and resource
//! tracker. Label resolution is performed once at construction and cached in
//! a `HashMap` for O(1) lookups during execution.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use crate::decoherence::MonitorStats;
use crate::deferred::Deferral;
use crate::ecall::{EcallOutput, OutputCapture};
use crate::feedforward::Feedforward;
use crate::gaps::ParityStats;
use crate::isr::{IsrTable, UnhandledTrap};
use crate::psw::ProgramStateWord;
use crate::resource::ResourceTracker;
use crate::structure::Structures;
use crate::tags::{self, OutcomeUses, Postselection, UseKind};
use crate::thread_pool::SharedMemory;
use cqam_core::complex::C64;
use cqam_core::config::VmConfig;
use cqam_core::constants::CMEM_SIZE;
use cqam_core::error::{CqamError, NoPostselection};
use cqam_core::instruction::{Instruction, address_target};
use cqam_core::memory::{CMem, QMem};
use cqam_core::parser::{DataSection, SharedSection};
use cqam_core::quantum_backend::{QRegHandle, QuantumBackend};
use cqam_core::register::{ComplexRegFile, FloatRegFile, HybridRegFile, IntRegFile};
use cqam_core::tag::MeasTag;

/// The complete execution state of the CQAM virtual machine.
///
/// Contains the program counter, all register files, memory banks,
/// call stack, PSW, and the program being executed.
#[derive(Clone)]
pub struct ExecutionContext {
    /// Program counter: index into `self.program`.
    pub pc: usize,

    /// Integer register file: R0-R15 (16 x i64).
    pub iregs: IntRegFile,

    /// Float register file: F0-F15 (16 x f64).
    pub fregs: FloatRegFile,

    /// Complex register file: Z0-Z15 (16 x C64).
    pub zregs: ComplexRegFile,

    /// Hybrid register file: H0-H7 (8 x HybridValue).
    pub hregs: HybridRegFile,

    /// The shots behind each H register's distribution, when it holds the
    /// frequencies of shots a QPU ran: what `print_hist`'s standard errors
    /// divide by. `None` for exact probabilities and any other value.
    pub hreg_shots: [Option<u32>; 8],

    /// Quantum register file: Q0-Q7 (8 x `Option<QRegHandle>`).
    /// Separate from QMEM. These are the "live" quantum registers
    /// that QPREP, QKERNEL, and QOBSERVE operate on.
    pub qregs: [Option<QRegHandle>; 8],

    /// Classical memory: 2^20 cells of i64.
    pub cmem: CMem,

    /// Quantum memory: 256 slots of QRegHandle.
    pub qmem: QMem<QRegHandle>,

    /// Call stack for CALL/RET instructions.
    /// Each entry is the return address (PC value to resume at).
    pub call_stack: Vec<usize>,

    /// Program status word (condition flags, trap flags).
    pub psw: ProgramStateWord,

    /// VM configuration: fidelity thresholds, qubit defaults, backend flags.
    pub config: VmConfig,

    /// ISR vector table for trap handler dispatch.
    pub isr_table: IsrTable,

    /// Cumulative resource usage tracker.
    pub resource_tracker: ResourceTracker,

    /// The program being executed (IR form: one `Instruction` per word).
    /// Stored in `Arc` so the execution loop can hold an immutable reference
    /// to the program while mutating the rest of the context, avoiding
    /// per-cycle instruction clones.
    pub program: Arc<[Instruction]>,

    /// Label resolution cache: label name -> instruction index.
    /// Populated once during construction by `resolve_labels()`, then
    /// shared, like the program, by every copy of the context (HFORK's
    /// workers, the shot loop's replays).
    pub labels: Arc<HashMap<String, usize>>,

    /// Thread identity (0 = primary/single-threaded, 1..N-1 = workers).
    pub thread_id: u16,

    /// Configured thread count (from pragma/CLI, default 1).
    pub thread_count: u16,

    /// Whether this thread is inside a HATMS/HATME atomic section.
    pub in_atomic_section: bool,

    /// Shared memory region bounds (base, size). None if no .shared section.
    pub shared_region: Option<(u32, u32)>,

    /// Reference to shared memory (set during HFORK, None otherwise).
    /// All threads in a parallel region share the same SharedMemory instance.
    pub shared_memory: Option<Arc<SharedMemory>>,

    /// Remaining Bell pairs for QSTORE/QLOAD teleportation.
    pub bell_pair_budget: u32,

    /// Where ECALL output goes. `None` (the default) writes to the process's
    /// stdout/stderr; `Some` appends it to the shared buffer instead. A
    /// parallel region's output reaches it when the region ends.
    pub output_capture: Option<OutputCapture>,

    /// Whether each ECALL's output is delivered as a JSON Lines record
    /// ([`crate::jsonl`]) rather than as its text. Default: `false`.
    pub json_output: bool,

    /// The exit status an `ecall exit` set: this thread's, and from HMERGE
    /// on the largest of its and its workers'. `None` when no thread set
    /// one.
    pub exit_status: Option<u8>,

    /// Between HFORK and HMERGE, the buffer this thread's ECALL output waits
    /// in: thread 0 writes every thread's to `output_capture` (or stdout),
    /// in thread order, when the region ends. `None` outside a region.
    pub thread_output: Option<OutputCapture>,

    /// Maskable traps that halted a thread because no handler was installed,
    /// in the order they happened. Thread 0 records its own; workers' are
    /// merged in at HMERGE. Empty for a program that ran normally.
    pub unhandled_traps: Vec<UnhandledTrap>,

    /// Instructions this thread has executed, counting from the start of
    /// the program: a worker starts with thread 0's count at HFORK.
    /// Checked against `config.max_cycles` before each
    /// [`step`](crate::step::step).
    pub cycle_count: usize,

    /// Whether a mid-circuit measurement has run on this thread: until
    /// then no value is tagged, and a step skips the tags.
    pub tags_live: bool,

    /// The measurement tags of the CMEM cells that hold a tagged value; a
    /// cell not listed is untagged. Tags do not cross threads: the shared
    /// region's cells are not listed.
    pub cmem_tags: BTreeMap<u32, MeasTag>,

    /// The tag the CMEM cells written now take: the executing instruction's
    /// inputs ([`MeasTag::NONE`] between instructions).
    pub cmem_write_tag: MeasTag,

    /// How this thread has used mid-circuit measurement outcomes.
    pub outcome_uses: OutcomeUses,

    /// How this thread's quantum operations met the decoherence monitor.
    pub monitor_stats: MonitorStats,

    /// The parity measurements this thread made.
    pub parity_stats: ParityStats,

    /// When this thread's outcomes were read out, and its reactions to
    /// them (see [`crate::feedforward`]).
    pub feedforward: Feedforward,

    /// What the program alone says about each live register (see
    /// [`crate::structure`]).
    pub structures: Structures,

    /// The unavailable outcomes this thread's uses fixed by postselection.
    pub postselection: Postselection,

    /// The uses of outcomes this thread turned into controlled gates.
    pub deferral: Deferral,
    /// The Bell pairs this thread's teleportations (`qstore`, `qload`)
    /// spent.
    pub bell_pairs: BellPairs,
}

impl ExecutionContext {
    /// Create a new execution context for the given program.
    ///
    /// Initializes all register files to zero/empty, allocates memory,
    /// and resolves all labels in the program.
    pub fn new(program: Vec<Instruction>) -> Self {
        let program: Arc<[Instruction]> = program.into();
        let mut ctx = Self {
            pc: 0,
            iregs: IntRegFile::new(),
            fregs: FloatRegFile::new(),
            zregs: ComplexRegFile::new(),
            hregs: HybridRegFile::new(),
            hreg_shots: [None; 8],
            qregs: Default::default(), // [None; 8]
            cmem: CMem::new(),
            qmem: QMem::new(),
            call_stack: Vec::new(),
            psw: ProgramStateWord::new(),
            config: VmConfig::default(),
            isr_table: IsrTable::new(),
            resource_tracker: ResourceTracker::new(),
            labels: Arc::default(),
            thread_id: 0,
            thread_count: 1,
            in_atomic_section: false,
            shared_region: None,
            shared_memory: None,
            bell_pair_budget: VmConfig::default().bell_pair_budget,
            output_capture: None,
            json_output: false,
            exit_status: None,
            thread_output: None,
            unhandled_traps: Vec::new(),
            cycle_count: 0,
            tags_live: false,
            cmem_tags: BTreeMap::new(),
            cmem_write_tag: MeasTag::NONE,
            outcome_uses: OutcomeUses::default(),
            monitor_stats: MonitorStats::default(),
            parity_stats: ParityStats::default(),
            feedforward: Feedforward::default(),
            structures: Structures::default(),
            postselection: Postselection::default(),
            deferral: Deferral::default(),
            bell_pairs: BellPairs::default(),
            program,
        };
        ctx.resolve_labels();
        ctx
    }

    /// Load a program's `.data` section into CMEM, and its `.shared` section
    /// at its base address, marking that region as shared for HFORK.
    ///
    /// # Errors
    ///
    /// [`CqamError::AddressOutOfRange`] if the `.data` section has more
    /// cells than CMEM.
    pub fn load_sections(
        &mut self,
        data: Option<&DataSection>,
        shared: &SharedSection,
    ) -> Result<(), CqamError> {
        if let Some(ds) = data.filter(|ds| !ds.cells.is_empty()) {
            self.cmem.load_data(&ds.cells)?;
        }
        if !shared.cells.is_empty() {
            let end = shared.base as usize + shared.cells.len();
            if end > CMEM_SIZE {
                return Err(CqamError::AddressOutOfRange {
                    instruction: ".shared preload".to_string(),
                    address: end as i64 - 1,
                });
            }
            for (i, &val) in shared.cells.iter().enumerate() {
                self.cmem.store(shared.base + i as u32, val);
            }
            // VM convention: (base, size).
            self.shared_region = Some((shared.base, shared.cells.len() as u32));
        }
        Ok(())
    }

    /// Install the VM configuration, including the settings that are copied
    /// into the context (thread count, Bell pair budget).
    pub fn apply_config(&mut self, config: VmConfig) {
        self.thread_count = config.default_threads;
        self.bell_pair_budget = config.bell_pair_budget;
        self.config = config;
    }

    /// Deliver ECALL output: in a parallel region to this thread's buffer,
    /// otherwise to the capture buffer if one is installed, or to
    /// stdout/stderr.
    pub fn emit(&self, output: EcallOutput) {
        crate::ecall::deliver(self.thread_output.as_ref().or(self.output_capture.as_ref()), output);
    }

    /// Store a new handle in a Q register, releasing any previous handle via the backend.
    pub fn set_qreg<B: QuantumBackend + ?Sized>(
        &mut self,
        idx: u8,
        handle: QRegHandle,
        backend: &mut B,
    ) {
        if let Some(old) = self.qregs[idx as usize].take() {
            backend.release(old);
        }
        self.qregs[idx as usize] = Some(handle);
    }

    /// Read every distribution an H register holds on a device back into a
    /// [`HybridValue::Dist`](cqam_core::register::HybridValue::Dist).
    pub fn hregs_to_host(&mut self) -> Result<(), CqamError> {
        for value in self.hregs.as_slice_mut() {
            if let cqam_core::register::HybridValue::DeviceDist(dist) = value {
                *value = cqam_core::register::HybridValue::Dist(dist.0.read()?);
            }
        }
        Ok(())
    }

    /// Take a handle from a Q register (for destructive operations).
    pub fn take_qreg(&mut self, idx: u8) -> Option<QRegHandle> {
        self.qregs[idx as usize].take()
    }

    /// Advance the program counter by one.
    pub fn advance_pc(&mut self) {
        self.pc += 1;
    }

    /// Reset the program counter to zero.
    pub fn reset_pc(&mut self) {
        self.pc = 0;
    }

    /// Get the instruction at the current PC, or None if past end-of-program.
    pub fn current_line(&self) -> Option<&Instruction> {
        self.program.get(self.pc)
    }

    /// The instruction index of a jump target: a label name (resolved via
    /// the label cache) or a numeric address in `@N` format (used by decoded
    /// binary programs).
    /// Returns `Err(CqamError::UnresolvedLabel)` if the label is not found.
    pub fn resolve_target(&self, label: &str) -> Result<usize, CqamError> {
        self.labels
            .get(label)
            .copied()
            .or_else(|| address_target(label))
            .ok_or_else(|| CqamError::UnresolvedLabel(label.to_string()))
    }

    /// Jump to the instruction at the given label or numeric address.
    /// See [`ExecutionContext::resolve_target`].
    pub fn jump_to_label(&mut self, label: &str) -> Result<(), CqamError> {
        self.pc = self.resolve_target(label)?;
        Ok(())
    }

    /// Push the current PC+1 onto the call stack (for CALL instruction).
    pub fn push_call(&mut self) {
        self.call_stack.push(self.pc + 1);
    }

    /// Pop the top of the call stack (for RET instruction).
    ///
    /// Returns `None` if the call stack is empty (indicating a RET from
    /// the top-level, which should be treated as HALT).
    pub fn pop_call(&mut self) -> Option<usize> {
        self.call_stack.pop()
    }

    // =========================================================================
    // Shared-memory-aware classical memory access
    // =========================================================================

    /// Load an i64 from classical memory, checking shared memory first.
    ///
    /// If `shared_memory` is set and the address falls within the shared region,
    /// the value is read from shared memory (snapshot outside atomic sections,
    /// live data inside). Otherwise falls back to local CMEM.
    ///
    /// # Panics
    ///
    /// If `addr` is not a CMEM address; the executor checks it first.
    pub fn cmem_load(&self, addr: u32) -> i64 {
        if let Some(ref sm) = self.shared_memory
            && let Some(val) = sm.read(addr, self.in_atomic_section)
        {
            return val;
        }
        self.cmem.load(addr)
    }

    /// Store an i64 to classical memory, respecting shared-memory constraints.
    ///
    /// If `shared_memory` is set and the address falls within the shared region,
    /// writes are only permitted inside an atomic section (HATMS/HATME).
    /// Returns `Err(CqamError::SharedMemoryViolation)` on illegal writes.
    ///
    /// # Panics
    ///
    /// If `addr` is not a CMEM address; the executor checks it first.
    pub fn cmem_store(&mut self, addr: u32, val: i64) -> Result<(), CqamError> {
        if let Some(ref sm) = self.shared_memory
            && sm.contains(addr)
        {
            if self.cmem_write_tag.is_unavailable() {
                return Err(tags::unavailable(
                    "a store to shared memory",
                    self.cmem_write_tag,
                    NoPostselection::SharedStore,
                ));
            }
            if self.cmem_write_tag.is_measured() {
                self.outcome_uses.count(UseKind::Output);
            }
            if self.in_atomic_section {
                sm.write(addr, val).ok_or(CqamError::SharedMemoryViolation {
                    address: addr,
                    thread_id: self.thread_id,
                })?;
            } else {
                return Err(CqamError::SharedMemoryViolation {
                    address: addr,
                    thread_id: self.thread_id,
                });
            }
            return Ok(());
        }
        self.cmem.store(addr, val);
        if self.cmem_write_tag.is_measured() {
            self.cmem_tags.insert(addr, self.cmem_write_tag);
        } else if !self.cmem_tags.is_empty() {
            self.cmem_tags.remove(&addr);
        }
        Ok(())
    }

    /// The join of the tags of the `cells` CMEM cells from `addr`.
    pub fn cmem_tag(&self, addr: u32, cells: u32) -> MeasTag {
        if self.cmem_tags.is_empty() {
            return MeasTag::NONE;
        }
        let end = addr.saturating_add(cells);
        self.cmem_tags.range(addr..end).map(|(_, tag)| *tag).collect()
    }

    /// Set the tag every value written from now on takes: registers, flags
    /// and CMEM cells.
    pub fn set_write_tag(&mut self, tag: MeasTag) {
        self.iregs.set_write_tag(tag);
        self.fregs.set_write_tag(tag);
        self.zregs.set_write_tag(tag);
        self.hregs.set_write_tag(tag);
        self.psw.write_tag = tag;
        self.cmem_write_tag = tag;
    }

    /// Load an f64 from classical memory (stored as bit-cast i64).
    pub fn cmem_load_f64(&self, addr: u32) -> f64 {
        f64::from_bits(self.cmem_load(addr) as u64)
    }

    /// Store an f64 to classical memory (stored as bit-cast i64).
    pub fn cmem_store_f64(&mut self, addr: u32, val: f64) -> Result<(), CqamError> {
        self.cmem_store(addr, val.to_bits() as i64)
    }

    /// Load a complex number from two consecutive classical memory cells
    /// (real part first).
    pub fn cmem_load_c64(&self, addr: u32) -> C64 {
        let re = self.cmem_load_f64(addr);
        let im = self.cmem_load_f64(addr + 1);
        C64(re, im)
    }

    /// Store a complex number to two consecutive classical memory cells
    /// (real part first).
    pub fn cmem_store_c64(&mut self, addr: u32, val: C64) -> Result<(), CqamError> {
        self.cmem_store_f64(addr, val.0)?;
        self.cmem_store_f64(addr + 1, val.1)
    }

    /// Scan the program for Label instructions and populate the label cache.
    ///
    /// Called once during construction. Subsequent label lookups are O(1)
    /// via the HashMap, replacing the previous O(n) linear scan per jump.
    fn resolve_labels(&mut self) {
        let labels = self.program.iter().enumerate().filter_map(|(idx, instr)| match instr {
            Instruction::Label(name) => Some((name.clone(), idx)),
            _ => None,
        });
        self.labels = Arc::new(labels.collect());
    }
}

/// The Bell pairs teleportations spent, for the hardware-gap report.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BellPairs {
    /// Teleportations: `qstore` and `qload`.
    pub transfers: u64,
    /// The pairs they spent: one per attempt to share one, failed
    /// (heralded) attempts included.
    pub pairs: u64,
}

impl BellPairs {
    /// Add another thread's counts.
    pub fn add(&mut self, other: &BellPairs) {
        self.transfers += other.transfers;
        self.pairs += other.pairs;
    }
}
