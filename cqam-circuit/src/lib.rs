//! CircuitBackend: QPU-mode QuantumBackend that buffers ops into a circuit IR,
//! compiles them via cqam-micro, and submits to a QpuBackend for execution.
//!
//! # Known limitations
//!
//! - Mid-circuit measurement (`measure_qubit`) has no classical feedback: the
//!   circuit runs only at the register's observation, so the outcome is not
//!   known when the program reads it. `measure_qubit` returns a placeholder
//!   (0) and [`mid_circuit_feedback`](QuantumBackend::mid_circuit_feedback)
//!   is false: the VM tags the outcome unavailable. The first 64 such
//!   measurements get a postselection slot: when the program uses an
//!   outcome (a branch, a gate operand, an output), the VM fixes it at the
//!   placeholder ([`postselect`](QuantumBackend::postselect)), and the
//!   observation of its circuit keeps only the shots where it read 0. The
//!   program's results are then those of the path 0 picks, at the cost of
//!   the discarded shots. Past 64, or once its circuit has run, a use
//!   stops the program with `CqamError::OutcomeUnavailable`. A device that
//!   runs dynamic circuits ([`QpuBackend::dynamic_circuits`]) takes gates
//!   conditioned on an outcome (`Op::Conditioned`, from
//!   [`RegisterOp::Conditioned`]): a circuit with one goes to it decomposed
//!   to standard gates ([`QpuBackend::submit_dynamic`]), since native
//!   mapping has no conditioned gate.
//! - `ObserveMode::Prob` is approximated from shot counts.
//! - A partial trace (`qptrace`) leaves the dropped qubits in the circuit,
//!   unmeasured: their ops stay part of the kept register's history.
//! - State inspection methods (purity, diagonal_probs, etc.) are unsupported.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use rand::SeedableRng;
use rand::{Rng as _, RngCore};
use rand_chacha::ChaCha8Rng;

use cqam_core::circuit_ir::{
    ApplyGate1q, ApplyGate2q, ApplyKernel, Barrier, Conditioned, Gate1q, Gate2q, MicroProgram,
    Observe, Op, PrepProduct, Prepare, QWire, Reset,
};
use cqam_core::complex::C64;
use cqam_core::error::CqamError;
use cqam_core::instruction::{DistId, KernelId, ObserveMode};
use cqam_core::quantum_backend::{
    Capabilities, DIST_FLOOR, KernelParams, MeasResult, ObserveResult, Precision, QOpResult,
    QRegHandle, QuantumBackend, RegisterOp,
};

use cqam_micro::decompose::decompose_to_standard;
use cqam_micro::native_map::clbits_read;
pub use cqam_micro::pass::OptLevel;
use cqam_micro::pipeline::CompilationPipeline;
use cqam_qpu::traits::{
    CalibrationData, CircuitQuantumBackend, ConvergenceCriterion, QpuBackend, QpuMetrics,
    TargetOutcome,
};

// =============================================================================
// WireAllocator
// =============================================================================

/// Monotonic logical qubit wire allocator.
///
/// Allocates contiguous wire ranges for each `prep()` call. Wires are NOT
/// recycled within a buffer lifetime (prep-to-observe). Reset is called
/// when the buffer is flushed.
#[derive(Clone)]
struct WireAllocator {
    next_wire: u32,
}

impl WireAllocator {
    fn new() -> Self {
        Self { next_wire: 0 }
    }

    /// Allocate `n` contiguous wires. Returns the wire vector.
    fn alloc(&mut self, n: u8) -> Vec<QWire> {
        let start = self.next_wire;
        self.next_wire += n as u32;
        (start..self.next_wire).map(QWire).collect()
    }

    /// Reset to wire 0 (call after buffer flush).
    fn reset(&mut self) {
        self.next_wire = 0;
    }
}

// =============================================================================
// Gate recognition matrices (for apply_single_gate / apply_two_qubit_gate)
// =============================================================================

const TOLERANCE: f64 = 1e-8;

fn c64_close(a: C64, b: C64) -> bool {
    (a.0 - b.0).abs() < TOLERANCE && (a.1 - b.1).abs() < TOLERANCE
}

fn mat4_close(a: &[C64; 4], b: &[C64; 4]) -> bool {
    a.iter().zip(b.iter()).all(|(&x, &y)| c64_close(x, y))
}

fn mat16_close(a: &[C64; 16], b: &[C64; 16]) -> bool {
    a.iter().zip(b.iter()).all(|(&x, &y)| c64_close(x, y))
}

// Standard gate matrices (row-major, C64)
#[rustfmt::skip]
const H_MAT: [C64; 4] = [
    C64(std::f64::consts::FRAC_1_SQRT_2, 0.0), C64(std::f64::consts::FRAC_1_SQRT_2, 0.0),
    C64(std::f64::consts::FRAC_1_SQRT_2, 0.0), C64(-std::f64::consts::FRAC_1_SQRT_2, 0.0),
];
const X_MAT: [C64; 4] = [C64(0.0, 0.0), C64(1.0, 0.0), C64(1.0, 0.0), C64(0.0, 0.0)];
const Y_MAT: [C64; 4] = [C64(0.0, 0.0), C64(0.0, -1.0), C64(0.0, 1.0), C64(0.0, 0.0)];
const Z_MAT: [C64; 4] = [C64(1.0, 0.0), C64(0.0, 0.0), C64(0.0, 0.0), C64(-1.0, 0.0)];
const S_MAT: [C64; 4] = [C64(1.0, 0.0), C64(0.0, 0.0), C64(0.0, 0.0), C64(0.0, 1.0)];
const SDG_MAT: [C64; 4] = [C64(1.0, 0.0), C64(0.0, 0.0), C64(0.0, 0.0), C64(0.0, -1.0)];
/// e^{i*pi/4} = (1+i) / sqrt(2): real and imaginary parts.
const FRAC_1_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
static T_MAT: [C64; 4] = [
    C64(1.0, 0.0),
    C64(0.0, 0.0),
    C64(0.0, 0.0),
    C64(FRAC_1_SQRT_2, FRAC_1_SQRT_2), // e^{i*pi/4}
];
static TDG_MAT: [C64; 4] = [
    C64(1.0, 0.0),
    C64(0.0, 0.0),
    C64(0.0, 0.0),
    C64(FRAC_1_SQRT_2, -FRAC_1_SQRT_2), // e^{-i*pi/4}
];

fn recognize_gate1q(mat: &[C64; 4]) -> Gate1q {
    if mat4_close(mat, &H_MAT) {
        return Gate1q::H;
    }
    if mat4_close(mat, &X_MAT) {
        return Gate1q::X;
    }
    if mat4_close(mat, &Y_MAT) {
        return Gate1q::Y;
    }
    if mat4_close(mat, &Z_MAT) {
        return Gate1q::Z;
    }
    if mat4_close(mat, &S_MAT) {
        return Gate1q::S;
    }
    if mat4_close(mat, &SDG_MAT) {
        return Gate1q::Sdg;
    }
    if mat4_close(mat, &T_MAT) {
        return Gate1q::T;
    }
    if mat4_close(mat, &TDG_MAT) {
        return Gate1q::Tdg;
    }
    // Any other unitary becomes U3. Its global phase is dropped: the gate
    // acts on a whole register, where that phase cannot be observed.
    cqam_core::circuit_ir::Zyz::of(mat).gate()
}

// CX / CNOT 4x4 matrix (row-major, |00>,|01>,|10>,|11> basis)
#[allow(clippy::zero_prefixed_literal)]
#[rustfmt::skip]
const CX_MAT: [C64; 16] = [
    C64(1.0,0.0), C64(0.0,0.0), C64(0.0,0.0), C64(0.0,0.0),
    C64(0.0,0.0), C64(1.0,0.0), C64(0.0,0.0), C64(0.0,0.0),
    C64(0.0,0.0), C64(0.0,0.0), C64(0.0,0.0), C64(1.0,0.0),
    C64(0.0,0.0), C64(0.0,0.0), C64(1.0,0.0), C64(0.0,0.0),
];

// CZ 4x4 matrix
#[rustfmt::skip]
const CZ_MAT: [C64; 16] = [
    C64(1.0,0.0), C64(0.0,0.0), C64(0.0,0.0), C64(0.0,0.0),
    C64(0.0,0.0), C64(1.0,0.0), C64(0.0,0.0), C64(0.0,0.0),
    C64(0.0,0.0), C64(0.0,0.0), C64(1.0,0.0), C64(0.0,0.0),
    C64(0.0,0.0), C64(0.0,0.0), C64(0.0,0.0), C64(-1.0,0.0),
];

// SWAP 4x4 matrix
#[rustfmt::skip]
const SWAP_MAT: [C64; 16] = [
    C64(1.0,0.0), C64(0.0,0.0), C64(0.0,0.0), C64(0.0,0.0),
    C64(0.0,0.0), C64(0.0,0.0), C64(1.0,0.0), C64(0.0,0.0),
    C64(0.0,0.0), C64(1.0,0.0), C64(0.0,0.0), C64(0.0,0.0),
    C64(0.0,0.0), C64(0.0,0.0), C64(0.0,0.0), C64(1.0,0.0),
];

fn recognize_gate2q(mat: &[C64; 16]) -> Gate2q {
    if mat16_close(mat, &CX_MAT) {
        return Gate2q::Cx;
    }
    if mat16_close(mat, &CZ_MAT) {
        return Gate2q::Cz;
    }
    if mat16_close(mat, &SWAP_MAT) {
        return Gate2q::Swap;
    }
    Gate2q::Custom(Box::new(*mat))
}

// =============================================================================
// CircuitBackend
// =============================================================================

/// A `QuantumBackend` that buffers quantum operations into a circuit IR,
/// compiles via the `cqam-micro` pipeline, and submits to a QPU backend.
///
/// # Type parameter
/// `Q: QpuBackend` -- the underlying QPU backend (e.g., `MockQpuBackend`).
pub struct CircuitBackend<Q: QpuBackend> {
    qpu: Q,
    pipeline: CompilationPipeline,
    buffer: Option<MicroProgram>,
    wire_allocator: WireAllocator,
    handle_wires: HashMap<u64, Vec<QWire>>,
    /// The wires traced out of a register (`qptrace`): none is a qubit of
    /// it, but their ops are its history, so its observation's circuit
    /// takes them along and leaves them unmeasured.
    handle_traced: HashMap<u64, Vec<QWire>>,
    handle_num_qubits: HashMap<u64, u8>,
    /// Distribution used for initial prep (for clone_state duplication).
    handle_dist: HashMap<u64, DistId>,
    next_handle: u64,
    /// Handles that have had at least one gate/kernel applied (for clone_state).
    evolved_handles: HashSet<u64>,
    convergence: ConvergenceCriterion,
    shot_budget: u32,
    metrics: QpuMetrics,
    /// This thread's observations, and how many of them the shot budget
    /// ended before their estimates converged.
    observations: ObservationCount,
    /// Draws for sample-mode observations: seeded from entropy until
    /// `set_rng_seed`, and advanced by every draw.
    rng: ChaCha8Rng,
    /// Each register's estimated success probability (the predicted
    /// decoherence monitor), when it is kept
    /// ([`set_predicted_monitor`](Self::set_predicted_monitor)): absent
    /// for a register means 1.
    esp: Option<HashMap<u64, f64>>,
    /// The device's calibration, fetched once: every compile and the
    /// estimates use it.
    calibration: Option<Arc<dyn CalibrationData>>,
    /// The mid-circuit measurements postselection can fix, by slot.
    slots: Vec<Slot>,
    /// The slot of the latest mid-circuit measurement, if it got one.
    last_slot: Option<u8>,
    /// Bumped whenever the wires are numbered afresh, so that a slot never
    /// names a later circuit's measurement.
    epoch: u32,
    /// The shots postselection kept, and those its circuits ran, since the
    /// VM last took them.
    postselected_shots: (u64, u64),
    /// The shots behind the latest observation's result, those
    /// postselection kept.
    observed_shots: Option<u32>,
}

/// The slots a run has: one per mid-circuit measurement, up to 64 (a
/// measurement tag keeps them in a 64-bit mask).
const SLOTS: usize = 64;

/// A mid-circuit measurement postselection can fix: the `nth` measurement
/// of `wire` in the circuit of `epoch`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Slot {
    epoch: u32,
    wire: QWire,
    nth: u32,
    /// Fixed at 0: its circuit keeps the shots where it read 0.
    fixed: bool,
    /// Its circuit has run (or been dropped): too late to fix it.
    done: bool,
}

/// A backend's observations, and how many of them the shot budget ended
/// before their estimates converged.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ObservationCount {
    /// Observations submitted to the QPU.
    pub observed: u32,
    /// Those whose estimates had not converged when the budget ran out.
    pub unconverged: u32,
}

/// The generator streams, from 2^63 up, that seed the QPU's sampling: the
/// backend's own draws use stream 0 or a thread's id, and key derivation
/// u64::MAX.
const QPU_STREAMS: u64 = 1 << 63;

impl<Q: QpuBackend> CircuitBackend<Q> {
    /// Create a new CircuitBackend wrapping the given QPU backend.
    pub fn new(qpu: Q, convergence: ConvergenceCriterion, shot_budget: u32) -> Self {
        let gate_set = qpu.gate_set().clone();
        let connectivity = qpu.connectivity().clone();
        let pipeline = CompilationPipeline::new(gate_set, connectivity, 64);
        Self {
            qpu,
            pipeline,
            buffer: None,
            wire_allocator: WireAllocator::new(),
            handle_wires: HashMap::new(),
            handle_traced: HashMap::new(),
            handle_num_qubits: HashMap::new(),
            handle_dist: HashMap::new(),
            next_handle: 0,
            evolved_handles: HashSet::new(),
            convergence,
            shot_budget,
            metrics: QpuMetrics::default(),
            observations: ObservationCount::default(),
            rng: ChaCha8Rng::from_entropy(),
            esp: None,
            calibration: None,
            slots: Vec::new(),
            last_slot: None,
            epoch: 0,
            postselected_shots: (0, 0),
            observed_shots: None,
        }
    }

    /// The classical bits of `program` (its op order, [`clbits_read`]),
    /// as a mask, that read the fixed measurements among those of the
    /// circuit about to run on the wires `observed`; each slot of those
    /// is done.
    ///
    /// # Errors
    ///
    /// `QpuSubmissionFailed` if a fixed measurement's bit is past 63.
    fn postselection_mask(&mut self, observed: &HashSet<QWire>) -> Result<u64, CqamError> {
        let Some(buffer) = self.buffer.as_ref() else { return Ok(0) };
        let (mut clbit, mut mask) = (0u32, 0u64);
        let mut nth: HashMap<QWire, u32> = HashMap::new();
        for op in &buffer.ops {
            let mut wires = Vec::new();
            visit_wires(&mut op.clone(), |w| wires.push(*w));
            if !wires.is_empty() && !wires.iter().any(|w| observed.contains(w)) {
                continue;
            }
            if let Op::MeasQubit { wire } = *op {
                let k = nth.entry(wire).or_default();
                let epoch = self.epoch;
                let found = self
                    .slots
                    .iter_mut()
                    .find(|s| s.epoch == epoch && s.wire == wire && s.nth == *k && !s.done);
                if let Some(slot) = found {
                    slot.done = true;
                    if slot.fixed {
                        mask |= 1u64.checked_shl(clbit).ok_or_else(|| {
                            CqamError::QpuSubmissionFailed {
                                provider: "circuit backend".to_string(),
                                detail: "a postselected measurement's bit is past 63".to_string(),
                            }
                        })?;
                    }
                }
                *k += 1;
            }
            clbit += clbits_read(op);
        }
        Ok(mask)
    }

    /// Whether the device runs dynamic circuits
    /// ([`QpuBackend::dynamic_circuits`]).
    pub fn dynamic_circuits(&self) -> bool {
        self.qpu.dynamic_circuits()
    }

    /// Bound the compiled-circuit cache by `limits` from now on
    /// ([`CacheLimits::OFF`](cqam_core::lru::CacheLimits::OFF): compile
    /// every circuit anew).
    pub fn set_cache_limits(&mut self, limits: cqam_core::lru::CacheLimits) {
        self.pipeline.set_cache_limits(limits);
    }

    /// The compiler's counts: compilations, the cache's hits, misses and
    /// evictions, and the time the passes took, for this backend alone.
    pub fn compile_metrics(&self) -> &QpuMetrics {
        self.pipeline.metrics()
    }

    /// What the compiled-circuit cache did for this backend and every copy
    /// sharing it (`hfork` workers' backends), and the seconds they all
    /// spent compiling.
    pub fn shared_compile_stats(&self) -> (cqam_core::lru::CacheStats, f64) {
        (self.pipeline.shared_cache_stats(), self.pipeline.shared_compile_secs())
    }

    /// What the compiler's templates did, for this backend and every copy
    /// sharing them, and how many binds a guard refused
    /// ([`cqam_micro::pipeline::CompilationPipeline::template_stats`]).
    pub fn template_stats(&self) -> (cqam_core::lru::CacheStats, u64) {
        self.pipeline.template_stats()
    }

    /// Bound the compiler's op cache by `limits` from now on: each op's
    /// decomposition, and the predicted monitor's circuits of one op
    /// ([`cqam_micro::cache::OpCache`]).
    pub fn set_op_cache_limits(&mut self, limits: cqam_core::lru::CacheLimits) {
        self.pipeline.set_op_cache_limits(limits);
    }

    /// What the op cache did, for this backend and every copy sharing it.
    pub fn op_cache_stats(&self) -> cqam_core::lru::CacheStats {
        self.pipeline.op_cache_stats()
    }

    /// Bound the device's own cache, if it has one (the mock QPU's
    /// distributions), by `limits` from now on
    /// ([`QpuBackend::set_cache_limits`]).
    pub fn set_qpu_cache_limits(&mut self, limits: cqam_core::lru::CacheLimits) {
        self.qpu.set_cache_limits(limits);
    }

    /// What the device's own cache holds and what it did, if it has one.
    pub fn qpu_cache_stats(&self) -> Option<(&'static str, cqam_core::lru::CacheStats)> {
        self.qpu.cache_stats()
    }

    /// Keep each register's estimated success probability from the
    /// device's calibration (the predicted decoherence monitor), or stop.
    /// Each operation is compiled on its own, as the register's circuit
    /// will be, and its native gates' estimated fidelity
    /// ([`CalibrationData::estimate_circuit_fidelity`]) multiplies the
    /// register's estimate. Compiling an operation twice costs time, so
    /// it is off unless the predicted monitor is selected.
    pub fn set_predicted_monitor(&mut self, on: bool) {
        self.esp = on.then(HashMap::new);
    }

    /// The device's calibration, fetched on first use.
    fn calibration(&mut self) -> Result<Arc<dyn CalibrationData>, CqamError> {
        if self.calibration.is_none() {
            self.calibration = Some(Arc::from(self.qpu.calibration()?));
        }
        Ok(self.calibration.clone().expect("fetched"))
    }

    /// The chance, by calibration, that `op` runs without error: the
    /// estimated fidelity of its native circuit, compiled on its own with
    /// its wires numbered from 0. Routing between it and its neighbours is
    /// not counted, so the estimate is optimistic on sparse hardware.
    fn op_success(&mut self, op: &Op) -> Result<f64, CqamError> {
        let mut op = op.clone();
        let mut index: HashMap<QWire, u32> = HashMap::new();
        visit_wires(&mut op, |w| {
            let next = index.len() as u32;
            *w = QWire(*index.entry(*w).or_insert(next));
        });
        let mut program = MicroProgram::new(index.len() as u32);
        program.push(op);
        let calibration = self.calibration()?;
        let native = self
            .pipeline
            .synthesize_op(&program, Some(calibration.as_ref()))
            .map_err(CqamError::from)?;
        Ok(calibration.estimate_circuit_fidelity(&native))
    }

    /// [`op_success`](Self::op_success) if estimates are kept, else
    /// `None`. Called before the op changes anything, so an error leaves
    /// the registers as they were.
    fn predict(&mut self, op: &Op) -> Result<Option<f64>, CqamError> {
        if self.esp.is_none() { Ok(None) } else { self.op_success(op).map(Some) }
    }

    /// Multiply register `h`'s estimate by `success` (an op's
    /// [`predict`](Self::predict)ion), returning it; `None` if estimates
    /// are not kept.
    fn scale_esp(&mut self, h: u64, success: Option<f64>) -> Option<f64> {
        let esp = self.esp_of(h)? * success?;
        self.set_esp(h, esp);
        Some(esp)
    }

    /// Register `h`'s estimate, if estimates are kept.
    fn esp_of(&self, h: u64) -> Option<f64> {
        self.esp.as_ref().map(|m| m.get(&h).copied().unwrap_or(1.0))
    }

    /// Forget register `h`'s estimate.
    fn release_esp(&mut self, h: u64) {
        if let Some(m) = self.esp.as_mut() {
            m.remove(&h);
        }
    }

    /// Record `esp` for register `h`, if estimates are kept.
    fn set_esp(&mut self, h: u64, esp: f64) {
        if let Some(m) = self.esp.as_mut() {
            m.insert(h, esp);
        }
    }

    /// This thread's observations so far, and how many of them the shot
    /// budget ended before their estimates converged.
    pub fn observation_count(&self) -> ObservationCount {
        self.observations
    }

    /// The shot budget of each observation.
    pub fn shot_budget(&self) -> u32 {
        self.shot_budget
    }

    /// Compile with the passes of `level` from now on (by default
    /// [`OptLevel::Full`]).
    pub fn set_opt_level(&mut self, level: OptLevel) {
        self.pipeline.set_opt_level(level);
    }

    /// Allocate a new handle with the given wires and qubit count. Returns the handle.
    fn alloc_handle(&mut self, wires: Vec<QWire>, num_qubits: u8) -> QRegHandle {
        let id = self.next_handle;
        self.next_handle += 1;
        self.handle_wires.insert(id, wires);
        self.handle_num_qubits.insert(id, num_qubits);
        QRegHandle(id)
    }

    /// Validate that a handle exists, returning its wire list.
    fn validate_handle(&self, handle: QRegHandle) -> Result<&Vec<QWire>, CqamError> {
        self.handle_wires.get(&handle.0).ok_or(CqamError::UnknownHandle { handle: handle.0 })
    }

    /// Validate that a qubit index is in range for the given handle.
    fn validate_qubit(&self, handle: QRegHandle, qubit: u8) -> Result<QWire, CqamError> {
        let wires = self.validate_handle(handle)?;
        let idx = qubit as usize;
        if idx >= wires.len() {
            return Err(CqamError::QuantumIndexOutOfRange {
                instruction: "circuit_backend".to_string(),
                index: idx,
                limit: wires.len(),
            });
        }
        Ok(wires[idx])
    }

    /// Ensure a buffer exists, creating one if needed. Returns a mutable ref.
    fn ensure_buffer(&mut self) -> &mut MicroProgram {
        if self.buffer.is_none() {
            self.buffer = Some(MicroProgram::new(0));
        }
        self.buffer.as_mut().unwrap()
    }

    /// Give `new_id` the wires of `old`, traced-out ones included: the state
    /// `old` evolves into after a gate, kernel, measurement or reset. Both
    /// are marked evolved, so neither can be cloned by re-preparing its
    /// distribution.
    fn derive_handle(&mut self, old: QRegHandle, new_id: u64) {
        if let Some(wires) = self.handle_wires.get(&old.0).cloned() {
            let nq = self.handle_num_qubits[&old.0];
            self.handle_wires.insert(new_id, wires);
            self.handle_num_qubits.insert(new_id, nq);
        }
        if let Some(traced) = self.handle_traced.get(&old.0).cloned() {
            self.handle_traced.insert(new_id, traced);
        }
        if let Some(esp) = self.esp_of(old.0) {
            self.set_esp(new_id, esp);
        }
        self.mark_evolved(old);
        self.mark_evolved(QRegHandle(new_id));
    }

    /// Mark a handle as evolved (a gate has been applied to it).
    fn mark_evolved(&mut self, handle: QRegHandle) {
        self.evolved_handles.insert(handle.0);
    }

    /// Buffer `gate` on qubit `target_qubit` of `handle`.
    fn push_gate1q(
        &mut self,
        handle: QRegHandle,
        target_qubit: u8,
        gate: Gate1q,
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        let wire = self.validate_qubit(handle, target_qubit)?;
        let num_qubits = self.handle_num_qubits[&handle.0];
        let op = Op::Gate1q(ApplyGate1q { wire, gate });
        let success = self.predict(&op)?;
        self.ensure_buffer().push(op);
        let new_id = self.next_handle;
        self.next_handle += 1;
        self.derive_handle(handle, new_id);
        let esp = self.scale_esp(new_id, success);
        Ok((QRegHandle(new_id), QOpResult { purity: 1.0, num_qubits, jumps: None, esp }))
    }

    /// Buffer `gate` on qubit `qubit` of `handle`, conditioned on the
    /// outcome in postselection slot `slot` (a dynamic circuit's gate).
    ///
    /// # Errors
    ///
    /// `QpuUnsupportedOperation` unless the backend
    /// [`can_condition`](QuantumBackend::can_condition) on the slot.
    fn push_conditioned(
        &mut self,
        handle: QRegHandle,
        slot: u8,
        qubit: u8,
        gate: Gate1q,
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        if !self.can_condition(handle, slot) {
            return Err(CqamError::QpuUnsupportedOperation {
                operation: "conditioned gate".to_string(),
                detail: format!(
                    "the outcome in slot {slot} is not one this register's pending circuit can \
                     condition on (or the device runs no dynamic circuits)"
                ),
            });
        }
        let s = self.slots[usize::from(slot)];
        let target = self.validate_qubit(handle, qubit)?;
        let num_qubits = self.handle_num_qubits[&handle.0];
        // The device's classical control adds no gate: the estimate is the
        // gate's own.
        let success =
            self.predict(&Op::Gate1q(ApplyGate1q { wire: target, gate: gate.clone() }))?;
        let op = Op::Conditioned(Conditioned { control: s.wire, nth: s.nth, target, gate });
        self.ensure_buffer().push(op);
        let new_id = self.next_handle;
        self.next_handle += 1;
        self.derive_handle(handle, new_id);
        let esp = self.scale_esp(new_id, success);
        Ok((QRegHandle(new_id), QOpResult { purity: 1.0, num_qubits, jumps: None, esp }))
    }

    /// Buffer `gate` on qubits `qubit_a` and `qubit_b` of `handle`.
    fn push_gate2q(
        &mut self,
        handle: QRegHandle,
        qubit_a: u8,
        qubit_b: u8,
        gate: Gate2q,
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        let wire_a = self.validate_qubit(handle, qubit_a)?;
        let wire_b = self.validate_qubit(handle, qubit_b)?;
        let num_qubits = self.handle_num_qubits[&handle.0];
        let op = Op::Gate2q(ApplyGate2q { wire_a, wire_b, gate });
        let success = self.predict(&op)?;
        self.ensure_buffer().push(op);
        let new_id = self.next_handle;
        self.next_handle += 1;
        self.derive_handle(handle, new_id);
        let esp = self.scale_esp(new_id, success);
        Ok((QRegHandle(new_id), QOpResult { purity: 1.0, num_qubits, jumps: None, esp }))
    }

    /// Take the ops on `wires` (the observed register's, its traced-out
    /// wires after its qubits) out of the buffer, as a circuit of their own
    /// in which the register's qubit i is wire i.
    ///
    /// Each live register has wires of its own, traced-out ones included,
    /// and no op spans two, so the other live registers' ops stay buffered
    /// for their own observations.
    /// Ops on wires no live register holds (a register released before it
    /// was observed) are dropped. Wires are numbered afresh once nothing is
    /// left buffered.
    fn take_register_circuit(&mut self, wires: &[QWire]) -> MicroProgram {
        let mut index: HashMap<QWire, u32> =
            wires.iter().enumerate().map(|(i, &w)| (w, i as u32)).collect();
        let observed: HashSet<QWire> = wires.iter().copied().collect();
        let live: HashSet<QWire> = self
            .handle_wires
            .iter()
            .filter(|(_, ws)| !ws.iter().any(|w| observed.contains(w)))
            .flat_map(|(id, ws)| ws.iter().chain(self.handle_traced.get(id).into_iter().flatten()))
            .copied()
            .collect();

        let ops = self.buffer.take().map(|b| b.ops).unwrap_or_default();
        let mut circuit = MicroProgram::new(0);
        let mut kept = Vec::new();
        for mut op in ops {
            let (mut on_observed, mut on_live, mut any) = (false, false, false);
            visit_wires(&mut op, |w| {
                on_observed |= observed.contains(w);
                on_live |= live.contains(w);
                any = true;
            });
            // An op on no wire (a global phase) goes with the circuit.
            if on_observed || !any {
                visit_wires(&mut op, |w| {
                    let next = index.len() as u32;
                    *w = QWire(*index.entry(*w).or_insert(next));
                });
                circuit.push(op);
            } else if on_live {
                kept.push(op);
            }
        }
        circuit.num_wires = index.len() as u32;

        if kept.is_empty() {
            self.wire_allocator.reset();
            // The wires are numbered afresh: no slot names one of them.
            self.epoch += 1;
        } else {
            let mut rest = MicroProgram::new(self.wire_allocator.next_wire);
            rest.ops = kept;
            self.buffer = Some(rest);
        }
        circuit
    }
}

impl<Q: QpuBackend> QuantumBackend for CircuitBackend<Q> {
    // =========================================================================
    // State preparation
    // =========================================================================

    fn prep(
        &mut self,
        dist: DistId,
        num_qubits: u8,
        _force_mixed: bool,
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        let wires = self.wire_allocator.alloc(num_qubits);
        let op = Op::Prep(Prepare { wires: wires.clone(), dist });
        let success = self.predict(&op)?;
        let buf = self.ensure_buffer();
        buf.num_wires = buf.num_wires.max(wires.last().map(|w| w.0 + 1).unwrap_or(0));
        buf.push(op);

        let handle = self.alloc_handle(wires, num_qubits);
        self.handle_dist.insert(handle.0, dist);
        let esp = self.scale_esp(handle.0, success);
        Ok((handle, QOpResult { purity: 1.0, num_qubits, jumps: None, esp }))
    }

    fn prep_from_amplitudes(
        &mut self,
        _amplitudes: &[C64],
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        Err(CqamError::QpuUnsupportedOperation {
            operation: "QENCODE".to_string(),
            detail: "arbitrary amplitude encoding not supported in circuit mode".to_string(),
        })
    }

    fn prep_mixed(
        &mut self,
        _ensemble: &[(f64, &[C64])],
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        Err(CqamError::QpuUnsupportedOperation {
            operation: "QMIXED".to_string(),
            detail: "mixed state preparation not supported in circuit mode".to_string(),
        })
    }

    fn prep_product_state(
        &mut self,
        handle: QRegHandle,
        amplitudes: &[(C64, C64)],
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        let wires = self.validate_handle(handle)?.clone();
        let num_qubits = self.handle_num_qubits[&handle.0];

        if amplitudes.len() > wires.len() {
            return Err(CqamError::QuantumIndexOutOfRange {
                instruction: "prep_product_state".to_string(),
                index: amplitudes.len(),
                limit: wires.len(),
            });
        }

        // Emit Op::PrepProduct into the circuit buffer
        let prep_wires: Vec<QWire> = wires[..amplitudes.len()].to_vec();
        let op =
            Op::PrepProduct(PrepProduct { wires: prep_wires, amplitudes: amplitudes.to_vec() });
        let success = self.predict(&op)?;
        self.ensure_buffer().push(op);

        let new_id = self.next_handle;
        self.next_handle += 1;
        self.derive_handle(handle, new_id);
        let esp = self.scale_esp(new_id, success);
        Ok((QRegHandle(new_id), QOpResult { purity: 1.0, num_qubits, jumps: None, esp }))
    }

    // =========================================================================
    // Gate / kernel application
    // =========================================================================

    fn apply_kernel(
        &mut self,
        handle: QRegHandle,
        kernel: KernelId,
        params: &KernelParams,
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        let wires = self.validate_handle(handle)?.clone();
        let num_qubits = self.handle_num_qubits[&handle.0];

        let op = Op::Kernel(ApplyKernel { wires: wires.clone(), kernel, params: params.clone() });
        let success = self.predict(&op)?;
        self.ensure_buffer().push(op);

        let new_id = self.next_handle;
        self.next_handle += 1;
        self.derive_handle(handle, new_id);
        let esp = self.scale_esp(new_id, success);
        Ok((QRegHandle(new_id), QOpResult { purity: 1.0, num_qubits, jumps: None, esp }))
    }

    fn apply_single_gate(
        &mut self,
        handle: QRegHandle,
        target_qubit: u8,
        gate: &[C64; 4],
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        self.push_gate1q(handle, target_qubit, recognize_gate1q(gate))
    }

    fn apply_two_qubit_gate(
        &mut self,
        handle: QRegHandle,
        qubit_a: u8,
        qubit_b: u8,
        gate: &[C64; 16],
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        self.push_gate2q(handle, qubit_a, qubit_b, recognize_gate2q(gate))
    }

    /// Structured gates go into the buffer as they are, symbolic parameters
    /// included.
    fn apply(
        &mut self,
        handle: QRegHandle,
        op: &RegisterOp<'_>,
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        match op {
            RegisterOp::SingleGate { qubit, gate } => {
                self.push_gate1q(handle, *qubit, gate.clone())
            }
            RegisterOp::TwoQubitGate { qubit_a, qubit_b, gate } => {
                self.push_gate2q(handle, *qubit_a, *qubit_b, gate.clone())
            }
            RegisterOp::Kernel { kernel, params } => self.apply_kernel(handle, *kernel, params),
            RegisterOp::CustomUnitary { unitary, dim } => {
                self.apply_custom_unitary(handle, unitary, *dim)
            }
            RegisterOp::Conditioned { slot, qubit, gate } => {
                self.push_conditioned(handle, *slot, *qubit, gate.clone())
            }
        }
    }

    fn apply_custom_unitary(
        &mut self,
        handle: QRegHandle,
        unitary: &[C64],
        dim: usize,
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        let num_qubits = self
            .handle_num_qubits
            .get(&handle.0)
            .copied()
            .ok_or(CqamError::UnknownHandle { handle: handle.0 })?;
        let expected_dim = 1usize << num_qubits;
        if dim != expected_dim {
            return Err(CqamError::TypeMismatch {
                instruction: "apply_custom_unitary".to_string(),
                detail: format!("dim {} does not match 2^n_qubits = {}", dim, expected_dim),
            });
        }

        let wires = self.handle_wires[&handle.0].clone();
        let op = Op::CustomUnitary { wires: wires.clone(), matrix: unitary.to_vec() };
        let success = self.predict(&op)?;
        self.ensure_buffer().push(op);

        let new_id = self.next_handle;
        self.next_handle += 1;
        self.derive_handle(handle, new_id);
        let esp = self.scale_esp(new_id, success);
        Ok((QRegHandle(new_id), QOpResult { purity: 1.0, num_qubits, jumps: None, esp }))
    }

    // =========================================================================
    // Observation / measurement
    // =========================================================================

    fn observe(
        &mut self,
        handle: QRegHandle,
        mode: ObserveMode,
        ctx0: usize,
        ctx1: usize,
    ) -> Result<ObserveResult, CqamError> {
        match mode {
            ObserveMode::Dist | ObserveMode::Sample | ObserveMode::Prob => {}
        }

        let wires = self.validate_handle(handle)?.clone();
        // The circuit takes the traced-out wires' ops along; only the
        // register's own qubits are measured.
        let mut history = wires.clone();
        history.extend(self.handle_traced.get(&handle.0).into_iter().flatten());
        let postselect = self.postselection_mask(&history.iter().copied().collect())?;
        self.ensure_buffer().push(Op::Measure(Observe { wires, mode, ctx0, ctx1 }));
        let buffer = self.take_register_circuit(&history);

        // A circuit with gates conditioned on its outcomes is a dynamic
        // circuit: native mapping has no such gate, so it goes to the
        // device decomposed to standard gates.
        let dynamic = buffer.ops.iter().any(|op| matches!(op, Op::Conditioned(_)));
        let native_circuit = if dynamic {
            None
        } else {
            // Compile with the calibration, if the device has one.
            let calibration = self.calibration().ok();
            let native = self
                .pipeline
                .synthesize(&buffer, calibration.as_deref())
                .map_err(CqamError::from)?;
            Some(native)
        };

        // A sample is one shot of the circuit, a draw from its outcomes'
        // distribution: all the mode asks for. The other modes estimate
        // probabilities and may take the whole budget.
        let sample = matches!(mode, ObserveMode::Sample);
        // Postselection may discard the one shot a sample needs.
        let budget =
            if sample && postselect == 0 { self.shot_budget.min(1) } else { self.shot_budget };
        // PROB wants one probability, its target's: only it must converge.
        let target = matches!(mode, ObserveMode::Prob).then(|| {
            let (shift, mask) = register_bits(&buffer);
            TargetOutcome { shift, mask, value: ctx0 as u64 }
        });
        let convergence = ConvergenceCriterion { target, ..self.convergence.clone() };
        let mut raw = match &native_circuit {
            Some(native) => self.qpu.submit(native, &convergence, budget)?,
            None => {
                let standard = decompose_to_standard(&buffer).map_err(CqamError::from)?;
                self.qpu.submit_dynamic(&standard, &convergence, budget)?
            }
        };
        if postselect != 0 {
            // The shots where every fixed measurement read 0, the path the
            // program followed.
            let run = raw.total_shots;
            raw.counts.retain(|&outcome, _| outcome & postselect == 0);
            raw.total_shots = raw.counts.values().sum();
            self.postselected_shots.0 += u64::from(raw.total_shots);
            self.postselected_shots.1 += u64::from(run);
            if raw.total_shots == 0 && run > 0 {
                return Err(CqamError::QpuSubmissionFailed {
                    provider: "circuit backend".to_string(),
                    detail: format!(
                        "postselection kept none of the {run} shots: no shot read the \
                         mid-circuit outcomes the program used as 0"
                    ),
                });
            }
        }
        let counts = register_counts(&buffer, &raw.counts);
        self.observed_shots = Some(raw.total_shots);

        // Update metrics. A sample estimates nothing that could fail to
        // converge.
        self.metrics = raw.metrics.clone();
        self.observations.observed = self.observations.observed.saturating_add(1);
        if !sample && !raw.metrics.converged {
            self.observations.unconverged = self.observations.unconverged.saturating_add(1);
        }

        // Every mode below divides by (or draws modulo) the shot count.
        if raw.total_shots == 0 {
            return Err(CqamError::QpuSubmissionFailed {
                provider: "circuit backend".to_string(),
                detail: format!("the job returned no shots to observe (shot budget {})", budget),
            });
        }

        // Build result
        let result = match mode {
            ObserveMode::Dist => {
                let total = raw.total_shots as f64;
                let dist: Vec<(u64, f64)> = counts
                    .iter()
                    .filter_map(|(&bitstring, &count)| {
                        let prob = count as f64 / total;
                        if prob >= DIST_FLOOR { Some((bitstring, prob)) } else { None }
                    })
                    .collect();
                ObserveResult::Dist(dist)
            }
            ObserveMode::Prob => {
                // Approximate P(|ctx0⟩) from shot counts.
                let total = raw.total_shots as f64;
                let target = ctx0 as u64;
                let count = counts.get(&target).copied().unwrap_or(0) as f64;
                ObserveResult::Prob(count / total.max(1.0))
            }
            ObserveMode::Sample => {
                // One shot, uniformly, so a bitstring in proportion to its
                // count (total_shots is not 0: checked above).
                let r: u32 = self.rng.gen_range(0..raw.total_shots);
                let chosen = pick_weighted(&counts, r);
                ObserveResult::Sample(chosen as i64)
            }
        };

        // Clean up handle
        self.handle_wires.remove(&handle.0);
        self.handle_traced.remove(&handle.0);
        self.handle_num_qubits.remove(&handle.0);
        self.handle_dist.remove(&handle.0);
        self.evolved_handles.remove(&handle.0);
        self.release_esp(handle.0);

        Ok(result)
    }

    fn measure_qubit(
        &mut self,
        handle: QRegHandle,
        target_qubit: u8,
    ) -> Result<(QRegHandle, MeasResult), CqamError> {
        let wire = self.validate_qubit(handle, target_qubit)?;

        // The outcome is not known until the circuit runs (see
        // mid_circuit_feedback); its readout's error counts in the estimate.
        let op = Op::MeasQubit { wire };
        let success = self.predict(&op)?;
        let buffer = self.ensure_buffer();
        let nth = buffer
            .ops
            .iter()
            .filter(|op| matches!(op, Op::MeasQubit { wire: w } if *w == wire))
            .count() as u32;
        buffer.push(op);
        self.last_slot = (self.slots.len() < SLOTS).then(|| {
            let slot = Slot { epoch: self.epoch, wire, nth, fixed: false, done: false };
            self.slots.push(slot);
            (self.slots.len() - 1) as u8
        });

        let new_id = self.next_handle;
        self.next_handle += 1;
        self.derive_handle(handle, new_id);
        let esp = self.scale_esp(new_id, success);

        Ok((
            QRegHandle(new_id),
            MeasResult {
                outcome: 0, // a placeholder: see mid_circuit_feedback
                purity: 1.0,
                jumps: None,
                esp,
            },
        ))
    }

    // =========================================================================
    // Composite operations
    // =========================================================================

    fn tensor_product(
        &mut self,
        handle_a: QRegHandle,
        handle_b: QRegHandle,
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        let wires_a = self.validate_handle(handle_a)?.clone();
        let wires_b = self.validate_handle(handle_b)?.clone();
        let nq_a = self.handle_num_qubits[&handle_a.0];
        let nq_b = self.handle_num_qubits[&handle_b.0];

        let mut merged_wires = wires_a;
        merged_wires.extend(wires_b);
        let num_qubits = nq_a + nq_b;
        let mut traced = self.handle_traced.remove(&handle_a.0).unwrap_or_default();
        traced.extend(self.handle_traced.remove(&handle_b.0).unwrap_or_default());
        let esp = self.esp_of(handle_a.0).zip(self.esp_of(handle_b.0)).map(|(a, b)| a * b);
        self.release_esp(handle_a.0);
        self.release_esp(handle_b.0);

        // Invalidate consumed source handles
        self.handle_wires.remove(&handle_a.0);
        self.handle_wires.remove(&handle_b.0);
        self.handle_num_qubits.remove(&handle_a.0);
        self.handle_num_qubits.remove(&handle_b.0);
        self.handle_dist.remove(&handle_a.0);
        self.handle_dist.remove(&handle_b.0);
        self.evolved_handles.remove(&handle_a.0);
        self.evolved_handles.remove(&handle_b.0);

        // No circuit op is pushed -- tensor product is wire-level bookkeeping.
        let handle = self.alloc_handle(merged_wires, num_qubits);
        if !traced.is_empty() {
            self.handle_traced.insert(handle.0, traced);
        }
        // Mark as evolved since the composite register should not be cloned
        self.evolved_handles.insert(handle.0);
        if let Some(esp) = esp {
            self.set_esp(handle.0, esp);
        }
        Ok((handle, QOpResult { purity: 1.0, num_qubits, jumps: None, esp }))
    }

    /// The register's first `num_qubits_a` qubits; the others are traced
    /// out. On hardware that is not an op but a measurement left out: the
    /// dropped qubits' ops stay in the circuit, entangling as they did, and
    /// the register's observation measures only the qubits kept, so it
    /// gives their marginal distribution.
    fn partial_trace(
        &mut self,
        handle: QRegHandle,
        num_qubits_a: u8,
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        let wires = self.validate_handle(handle)?.clone();
        let keep = num_qubits_a as usize;
        if keep == 0 || keep > wires.len() {
            return Err(CqamError::QuantumIndexOutOfRange {
                instruction: "QPTRACE".to_string(),
                index: keep,
                limit: wires.len(),
            });
        }
        let mut traced = self.handle_traced.get(&handle.0).cloned().unwrap_or_default();
        traced.extend_from_slice(&wires[keep..]);

        let new_id = self.next_handle;
        self.next_handle += 1;
        self.derive_handle(handle, new_id);
        self.handle_wires.insert(new_id, wires[..keep].to_vec());
        self.handle_num_qubits.insert(new_id, num_qubits_a);
        self.handle_traced.insert(new_id, traced);
        let esp = self.esp_of(new_id);
        Ok((
            QRegHandle(new_id),
            QOpResult { purity: 1.0, num_qubits: num_qubits_a, jumps: None, esp },
        ))
    }

    fn reset_qubit(
        &mut self,
        handle: QRegHandle,
        target_qubit: u8,
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        let wire = self.validate_qubit(handle, target_qubit)?;
        let num_qubits = self.handle_num_qubits[&handle.0];

        let op = Op::Reset(Reset { wire });
        let success = self.predict(&op)?;
        self.ensure_buffer().push(op);

        let new_id = self.next_handle;
        self.next_handle += 1;
        self.derive_handle(handle, new_id);
        let esp = self.scale_esp(new_id, success);
        Ok((QRegHandle(new_id), QOpResult { purity: 1.0, num_qubits, jumps: None, esp }))
    }

    // =========================================================================
    // Handle lifecycle
    // =========================================================================

    fn apply_teleportation_noise(&mut self, _handle: QRegHandle) -> Result<(), CqamError> {
        // No-op in circuit mode
        Ok(())
    }

    fn clone_state(&mut self, handle: QRegHandle) -> Result<QRegHandle, CqamError> {
        // Validate handle exists
        let _ = self.validate_handle(handle)?;

        // Cannot clone an evolved state (no-cloning theorem)
        if self.evolved_handles.contains(&handle.0) {
            return Err(CqamError::QpuUnsupportedOperation {
                operation: "clone_state".to_string(),
                detail: "cannot clone a quantum state that has been evolved in circuit mode (no-cloning theorem)".to_string(),
            });
        }

        // Freshly prepped: allocate a new handle pointing to fresh wires,
        // push a duplicate Op::Prep with the same distribution as the original
        let old_nq = self.handle_num_qubits[&handle.0];
        let old_dist = self.handle_dist.get(&handle.0).copied().unwrap_or(DistId::Zero);

        let new_wires = self.wire_allocator.alloc(old_nq);
        let op = Op::Prep(Prepare { wires: new_wires.clone(), dist: old_dist });
        let success = self.predict(&op)?;
        let buf = self.ensure_buffer();
        buf.num_wires = buf.num_wires.max(new_wires.last().map(|w| w.0 + 1).unwrap_or(0));
        buf.push(op);

        let new_handle = self.alloc_handle(new_wires, old_nq);
        self.scale_esp(new_handle.0, success);
        Ok(new_handle)
    }

    fn replace_state(&mut self, dst: QRegHandle, src: QRegHandle) -> Result<(), CqamError> {
        self.validate_handle(dst)?;
        let wires = self.validate_handle(src)?.clone();
        let traced = self.handle_traced.get(&src.0).cloned();
        let num_qubits = self.handle_num_qubits[&src.0];
        let dist = self.handle_dist.get(&src.0).copied();
        let evolved = self.evolved_handles.contains(&src.0);
        let esp = self.esp_of(src.0);
        self.release(src);
        self.release(dst);
        if let Some(esp) = esp {
            self.set_esp(dst.0, esp);
        }
        self.handle_wires.insert(dst.0, wires);
        if let Some(traced) = traced {
            self.handle_traced.insert(dst.0, traced);
        }
        self.handle_num_qubits.insert(dst.0, num_qubits);
        if let Some(dist) = dist {
            self.handle_dist.insert(dst.0, dist);
        }
        if evolved {
            self.evolved_handles.insert(dst.0);
        }
        Ok(())
    }

    fn release(&mut self, handle: QRegHandle) {
        self.handle_wires.remove(&handle.0);
        self.handle_traced.remove(&handle.0);
        self.handle_num_qubits.remove(&handle.0);
        self.handle_dist.remove(&handle.0);
        self.evolved_handles.remove(&handle.0);
        self.release_esp(handle.0);
    }

    fn reports_purity(&self) -> bool {
        false
    }

    fn esp(&self, handle: QRegHandle) -> Option<f64> {
        self.handle_wires.contains_key(&handle.0).then(|| self.esp_of(handle.0)).flatten()
    }

    fn num_qubits(&self, handle: QRegHandle) -> Result<u8, CqamError> {
        self.handle_num_qubits
            .get(&handle.0)
            .copied()
            .ok_or(CqamError::UnknownHandle { handle: handle.0 })
    }

    fn dimension(&self, handle: QRegHandle) -> Result<usize, CqamError> {
        let nq = self.num_qubits(handle)?;
        Ok(1 << nq)
    }

    // =========================================================================
    // Backend capabilities / limits
    // =========================================================================

    fn max_qubits(&self) -> u8 {
        let n = self.qpu.max_qubits();
        n.min(255) as u8
    }

    fn measurement_slot(&self) -> Option<u8> {
        self.last_slot
    }

    fn postselect(&mut self, slot: u8) -> Result<bool, CqamError> {
        // A slot names one measurement for the whole run. One fixed before
        // its circuit ran stays fixed: its circuit kept only the shots where
        // it read 0. One whose circuit was dropped unobserved can take any
        // value. One whose circuit ran unfiltered is too late.
        Ok(match self.slots.get_mut(usize::from(slot)) {
            Some(s) if s.fixed => true,
            Some(s) if !s.done => {
                s.fixed = true;
                true
            }
            _ => false,
        })
    }

    fn can_condition(&self, handle: QRegHandle, slot: u8) -> bool {
        self.qpu.dynamic_circuits()
            && self.slots.get(usize::from(slot)).is_some_and(|s| {
                !s.done
                    && s.epoch == self.epoch
                    && self.handle_wires.get(&handle.0).is_some_and(|ws| ws.contains(&s.wire))
            })
    }

    fn outcome_qubit(&self, handle: QRegHandle, slot: u8) -> Option<u8> {
        let s = self.slots.get(usize::from(slot))?;
        if s.done || s.epoch != self.epoch {
            return None;
        }
        let qubit = self.handle_wires.get(&handle.0)?.iter().position(|&w| w == s.wire)?;
        let ops = &self.buffer.as_ref()?.ops;
        let mut seen = 0;
        let at = ops.iter().position(|op| {
            let hit = matches!(op, Op::MeasQubit { wire } if *wire == s.wire);
            seen += u32::from(hit);
            hit && seen == s.nth + 1
        })?;
        let kept = ops[at + 1..].iter().all(|op| keeps_basis(op, s.wire));
        kept.then(|| u8::try_from(qubit).ok()).flatten()
    }

    fn take_postselected_shots(&mut self) -> (u64, u64) {
        std::mem::take(&mut self.postselected_shots)
    }

    fn observed_shots(&self) -> Option<u32> {
        self.observed_shots
    }

    fn mid_circuit_feedback(&self) -> bool {
        false
    }

    fn capabilities(&self) -> Capabilities {
        let max = self.max_qubits();
        Capabilities {
            name: "circuit".to_string(),
            precision: Precision::F64,
            max_pure_qubits: max,
            // Hardware registers are physical qubits; mixedness is noise.
            max_mixed_qubits: max,
        }
    }

    /// Seeds the QPU's own sampling too (a simulator's; hardware has none),
    /// from this seed on a stream of its own.
    fn set_rng_seed(&mut self, seed: u64) {
        self.rng = ChaCha8Rng::seed_from_u64(seed);
        let mut qpu = self.rng.clone();
        qpu.set_stream(QPU_STREAMS);
        self.qpu.set_seed(qpu.next_u64());
    }

    fn fork_rng(&mut self, thread_id: u16) {
        // As SimulationBackend::fork_rng: a fresh key from the current
        // state, then one stream per thread, so forked threads do not
        // replay each other's draws. The QPU's sampling, a copy of the
        // parent's, forks the same way on streams of its own.
        let mut derive = self.rng.clone();
        derive.set_stream(u64::MAX);
        let mut key = [0u8; 32];
        derive.fill_bytes(&mut key);
        self.rng = ChaCha8Rng::from_seed(key);
        self.rng.set_stream(thread_id as u64);
        let mut qpu = ChaCha8Rng::from_seed(key);
        qpu.set_stream(QPU_STREAMS | u64::from(thread_id));
        self.qpu.set_seed(qpu.next_u64());
    }

    fn fork_thread(&self, thread_id: u16) -> Self
    where
        Self: Clone,
    {
        // The circuit, its wires and its registers are thread 0's (a worker
        // starts with no register): the worker's first circuit starts at
        // wire 0, as thread 0's next one does after its next observation.
        // They are copied, then dropped: bookkeeping, small next to a state.
        let mut copy = self.clone();
        copy.buffer = None;
        copy.wire_allocator.reset();
        copy.handle_wires.clear();
        copy.handle_traced.clear();
        copy.handle_num_qubits.clear();
        copy.handle_dist.clear();
        copy.evolved_handles.clear();
        if let Some(esp) = copy.esp.as_mut() {
            esp.clear();
        }
        copy.observations = ObservationCount::default();
        // The worker's slots are its own; none names thread 0's wires.
        copy.slots.clear();
        copy.last_slot = None;
        copy.epoch += 1;
        copy.postselected_shots = (0, 0);
        copy.observed_shots = None;
        copy.fork_rng(thread_id);
        copy
    }

    // =========================================================================
    // State inspection -- all unsupported in circuit mode
    // =========================================================================

    fn purity(&self, _handle: QRegHandle) -> Result<f64, CqamError> {
        Err(CqamError::QpuUnsupportedOperation {
            operation: "purity".to_string(),
            detail: "state inspection not available in circuit mode".to_string(),
        })
    }

    fn is_pure(&self, _handle: QRegHandle) -> Result<bool, CqamError> {
        Err(CqamError::QpuUnsupportedOperation {
            operation: "is_pure".to_string(),
            detail: "state inspection not available in circuit mode".to_string(),
        })
    }

    fn diagonal_probabilities(&self, _handle: QRegHandle) -> Result<Vec<f64>, CqamError> {
        Err(CqamError::QpuUnsupportedOperation {
            operation: "diagonal_probs".to_string(),
            detail: "state inspection not available in circuit mode".to_string(),
        })
    }

    fn get_element(&self, _handle: QRegHandle, _row: usize, _col: usize) -> Result<C64, CqamError> {
        Err(CqamError::QpuUnsupportedOperation {
            operation: "get_element".to_string(),
            detail: "state inspection not available in circuit mode".to_string(),
        })
    }

    fn amplitude(&self, _handle: QRegHandle, _index: usize) -> Result<C64, CqamError> {
        Err(CqamError::QpuUnsupportedOperation {
            operation: "amplitude".to_string(),
            detail: "state inspection not available in circuit mode".to_string(),
        })
    }
}

/// A whole copy: the circuit buffered so far and its registers included,
/// with a copy of the QPU handle. (An HFORK worker's copy has neither:
/// see `fork_thread`.)
impl<Q: QpuBackend + Clone> Clone for CircuitBackend<Q> {
    fn clone(&self) -> Self {
        Self {
            qpu: self.qpu.clone(),
            pipeline: self.pipeline.clone(),
            buffer: self.buffer.clone(),
            wire_allocator: self.wire_allocator.clone(),
            handle_wires: self.handle_wires.clone(),
            handle_traced: self.handle_traced.clone(),
            handle_num_qubits: self.handle_num_qubits.clone(),
            handle_dist: self.handle_dist.clone(),
            next_handle: self.next_handle,
            evolved_handles: self.evolved_handles.clone(),
            convergence: self.convergence.clone(),
            shot_budget: self.shot_budget,
            metrics: self.metrics.clone(),
            observations: self.observations,
            rng: self.rng.clone(),
            esp: self.esp.clone(),
            calibration: self.calibration.clone(),
            slots: self.slots.clone(),
            last_slot: self.last_slot,
            epoch: self.epoch,
            postselected_shots: self.postselected_shots,
            observed_shots: self.observed_shots,
        }
    }
}

impl<Q: QpuBackend> CircuitQuantumBackend for CircuitBackend<Q> {
    fn metrics(&self) -> &QpuMetrics {
        &self.metrics
    }

    fn force_flush(&mut self) -> Result<(), CqamError> {
        if self.buffer.is_some() {
            let calib = self.calibration().ok();
            let buffer = self.buffer.as_ref().expect("checked");
            let _circuit = self.pipeline.synthesize(buffer, calib.as_deref()).map_err(|e| {
                let ce: CqamError = e.into();
                ce
            })?;
        }
        self.buffer = None;
        self.wire_allocator.reset();
        Ok(())
    }
}

// =============================================================================
// Helper: the wires an op acts on
// =============================================================================

/// Call `f` on each wire `op` acts on.
/// Whether `op` leaves `wire` in the computational basis state it holds:
/// it does not act on it, or acts on it diagonally (a diagonal gate, the
/// control of a CX, either qubit of a CZ, a measurement in that basis).
fn keeps_basis(op: &Op, wire: QWire) -> bool {
    let zero = |c: C64| c64_close(c, C64::ZERO);
    match op {
        Op::Gate1q(g) if g.wire == wire => {
            g.gate.matrix().is_some_and(|m| zero(m[1]) && zero(m[2]))
        }
        Op::Gate2q(g) if g.wire_a == wire || g.wire_b == wire => {
            // Row and column index ab, a the more significant bit.
            let side = |i: usize| if g.wire_a == wire { i >> 1 } else { i & 1 };
            let m = g.gate.matrix();
            (0..16).all(|i| side(i / 4) == side(i % 4) || zero(m[i]))
        }
        Op::MeasQubit { .. } | Op::Barrier(_) | Op::GlobalPhase(_) => true,
        // Its control is only read: the measurement's classical bit.
        Op::Conditioned(c) if c.target != wire => true,
        other => {
            let mut touches = false;
            visit_wires(&mut other.clone(), |w| touches |= *w == wire);
            !touches
        }
    }
}

fn visit_wires(op: &mut Op, mut f: impl FnMut(&mut QWire)) {
    match op {
        Op::Prep(Prepare { wires, .. })
        | Op::Kernel(ApplyKernel { wires, .. })
        | Op::CustomUnitary { wires, .. }
        | Op::Measure(Observe { wires, .. })
        | Op::Barrier(Barrier { wires })
        | Op::PrepProduct(PrepProduct { wires, .. }) => wires.iter_mut().for_each(f),
        Op::Gate1q(ApplyGate1q { wire, .. })
        | Op::MeasQubit { wire }
        | Op::Reset(Reset { wire }) => f(wire),
        Op::Gate2q(ApplyGate2q { wire_a, wire_b, .. }) => {
            f(wire_a);
            f(wire_b);
        }
        Op::Conditioned(Conditioned { control, target, .. }) => {
            f(control);
            f(target);
        }
        Op::GlobalPhase(_) => {}
    }
}

// =============================================================================
// Helper: the observed register's counts
// =============================================================================

/// The counts of the register `program`'s last op measures, from the counts
/// of every classical bit: the lowering numbers classical bits in program
/// order ([`clbits_read`]), so the register's are the last ones, its value
/// read as is. Outcomes of earlier measurements are summed over.
fn register_counts(
    program: &MicroProgram,
    counts: &std::collections::BTreeMap<u64, u32>,
) -> std::collections::BTreeMap<u64, u32> {
    let (base, mask) = register_bits(program);
    let mut out = std::collections::BTreeMap::new();
    for (&outcome, &count) in counts {
        *out.entry(outcome.checked_shr(base).unwrap_or(0) & mask).or_insert(0) += count;
    }
    out
}

/// Where the observed register's value sits in an outcome of `program`:
/// its first classical bit, and the mask of its bits once shifted down
/// (every bit when the program has no op).
fn register_bits(program: &MicroProgram) -> (u32, u64) {
    let Some((last, before)) = program.ops.split_last() else {
        return (0, u64::MAX);
    };
    let base: u32 = before.iter().map(clbits_read).sum();
    let mask = 1u64.checked_shl(clbits_read(last)).map_or(u64::MAX, |bit| bit - 1);
    (base, mask)
}

// =============================================================================
// Helper: weighted pick from BTreeMap counts
// =============================================================================

/// Counts are integers, so their sums as f64 are exact.
fn pick_weighted(counts: &std::collections::BTreeMap<u64, u32>, target: u32) -> u64 {
    match cqam_core::sampling::pick(counts.values().map(|&c| f64::from(c)), f64::from(target)) {
        Some(k) => *counts.keys().nth(k).expect("pick returns an index of the counts"),
        // Fallback: return last key
        None => *counts.keys().last().unwrap_or(&0),
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use cqam_core::instruction::KernelId;

    use cqam_core::native_ir::NativeGateSet;
    use cqam_qpu::mock::{MockCalibrationData, MockQpuBackend};
    use cqam_qpu::traits::{ConnectivityGraph, ConvergenceCriterion};

    fn make_backend() -> CircuitBackend<MockQpuBackend> {
        let qpu = MockQpuBackend::with_config(
            ConnectivityGraph::all_to_all(8),
            NativeGateSet::Superconducting,
            8,
            MockCalibrationData::default(),
            Some(42),
        );
        CircuitBackend::new(qpu, ConvergenceCriterion::default(), 1000)
    }

    // Helper: make Hadamard matrix
    fn h_gate() -> [C64; 4] {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        [C64(s, 0.0), C64(s, 0.0), C64(s, 0.0), C64(-s, 0.0)]
    }

    // Helper: Rx(1.0) — an arbitrary rotation not matched by any named gate
    fn rx_1_gate() -> [C64; 4] {
        let c = (0.5_f64).cos();
        let s = (0.5_f64).sin();
        [C64(c, 0.0), C64(0.0, -s), C64(0.0, -s), C64(c, 0.0)]
    }

    fn cx_gate() -> [C64; 16] {
        CX_MAT
    }

    #[test]
    fn test_prep_allocates_wires() {
        let mut cb = make_backend();
        let (h, res) = cb.prep(DistId::Zero, 2, false).unwrap();
        assert_eq!(res.num_qubits, 2);
        assert_eq!(cb.handle_num_qubits[&h.0], 2);
        let wires = &cb.handle_wires[&h.0];
        assert_eq!(wires.len(), 2);
        assert_eq!(wires[0], QWire(0));
        assert_eq!(wires[1], QWire(1));
        assert_eq!(cb.wire_allocator.next_wire, 2);
    }

    #[test]
    fn test_prep_pushes_op() {
        let mut cb = make_backend();
        let _ = cb.prep(DistId::Zero, 1, false).unwrap();
        let buf = cb.buffer.as_ref().unwrap();
        assert_eq!(buf.ops.len(), 1);
        assert!(matches!(&buf.ops[0], Op::Prep(_)));
    }

    #[test]
    fn test_apply_kernel_pushes_op() {
        let mut cb = make_backend();
        let (h, _) = cb.prep(DistId::Zero, 2, false).unwrap();
        let params = KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] };
        let _ = cb.apply_kernel(h, KernelId::Fourier, &params).unwrap();
        let buf = cb.buffer.as_ref().unwrap();
        // ops: Prep, Kernel
        assert_eq!(buf.ops.len(), 2);
        assert!(matches!(&buf.ops[1], Op::Kernel(_)));
    }

    #[test]
    fn test_apply_single_gate_h_recognized() {
        let mut cb = make_backend();
        let (h, _) = cb.prep(DistId::Zero, 1, false).unwrap();
        let gate = h_gate();
        let _ = cb.apply_single_gate(h, 0, &gate).unwrap();
        let buf = cb.buffer.as_ref().unwrap();
        if let Op::Gate1q(g) = &buf.ops[1] {
            assert!(matches!(g.gate, Gate1q::H), "Hadamard should be recognized");
        } else {
            panic!("Expected Gate1q op");
        }
    }

    #[test]
    fn test_apply_single_gate_arbitrary_unitary_becomes_u3() {
        // Arbitrary unitary (Rx(1.0)) that is not one of the 8 named gates should
        // now be decomposed to Gate1q::U3 via ZYZ Euler decomposition.
        let mut cb = make_backend();
        let (h, _) = cb.prep(DistId::Zero, 1, false).unwrap();
        let gate = rx_1_gate();
        let _ = cb.apply_single_gate(h, 0, &gate).unwrap();
        let buf = cb.buffer.as_ref().unwrap();
        if let Op::Gate1q(g) = &buf.ops[1] {
            assert!(
                matches!(g.gate, Gate1q::U3(_, _, _)),
                "Arbitrary unitary should be decomposed to U3, got {:?}",
                g.gate
            );
        } else {
            panic!("Expected Gate1q op");
        }
    }

    #[test]
    fn test_apply_two_qubit_gate_cx_recognized() {
        let mut cb = make_backend();
        let (h, _) = cb.prep(DistId::Zero, 2, false).unwrap();
        let gate = cx_gate();
        let _ = cb.apply_two_qubit_gate(h, 0, 1, &gate).unwrap();
        let buf = cb.buffer.as_ref().unwrap();
        if let Op::Gate2q(g) = &buf.ops[1] {
            assert!(matches!(g.gate, Gate2q::Cx), "CX should be recognized");
        } else {
            panic!("Expected Gate2q op");
        }
    }

    /// A two-qubit gate that is none of CX, CZ and SWAP is synthesized and
    /// runs on the QPU, on its qubits in the order given: on (1, 0) it maps
    /// |q1 q0> = |10> to i|01>.
    #[test]
    fn test_a_custom_two_qubit_gate_runs() {
        let (o, l) = (C64::ZERO, C64::ONE);
        // |00> -> e^{0.3i}|11>, |01> -> |00>, |10> -> i|01>, |11> -> -|10>.
        #[rustfmt::skip]
        let u = [
            o, l, o, o,
            o, o, C64::I, o,
            o, o, o, C64(-1.0, 0.0),
            C64::exp_i(0.3), o, o, o,
        ];
        let x = [o, l, l, o];
        let mut cb = make_backend();
        let (h, _) = cb.prep(DistId::Zero, 2, false).unwrap();
        let (h, _) = cb.apply_single_gate(h, 1, &x).unwrap();
        let (h, _) = cb.apply_two_qubit_gate(h, 1, 0, &u).unwrap();
        match cb.observe(h, ObserveMode::Dist, 0, 0).unwrap() {
            ObserveResult::Dist(dist) => assert_eq!(dist, [(0b10, 1.0)]),
            other => panic!("{other:?}"),
        }
    }

    /// A sweep of Ry(θ) then CX over θ in [0, π]: each angle compiles to
    /// its own circuit, and P(|11>) = sin²(θ/2), P(|00>) the rest. Run
    /// again, every angle is a cache hit with the same frequencies, so the
    /// cache keeps no circuit for the wrong angle.
    #[test]
    fn test_a_parameter_sweep() {
        let qpu = MockQpuBackend::with_config(
            ConnectivityGraph::all_to_all(8),
            NativeGateSet::Superconducting,
            8,
            MockCalibrationData::default(),
            Some(7),
        );
        // 4000 shots for every observation: the frequencies are within
        // 0.008 (one standard deviation) of the probabilities.
        let every_shot = ConvergenceCriterion {
            confidence: 0.99,
            max_error: 1e-9,
            min_batch_size: 4000,
            max_batch_size: 4000,
            ..ConvergenceCriterion::default()
        };
        let mut cb = CircuitBackend::new(qpu, every_shot, 4000);
        let ry = |t: f64| {
            let (s, c) = (t / 2.0).sin_cos();
            [C64(c, 0.0), C64(-s, 0.0), C64(s, 0.0), C64(c, 0.0)]
        };
        let angles: Vec<f64> = (0..=8).map(|k| std::f64::consts::PI * k as f64 / 8.0).collect();
        let mut first = Vec::new();
        for pass in 0..2 {
            for (k, &theta) in angles.iter().enumerate() {
                let (h, _) = cb.prep(DistId::Zero, 2, false).unwrap();
                let (h, _) = cb.apply_single_gate(h, 0, &ry(theta)).unwrap();
                let (h, _) = cb.apply_two_qubit_gate(h, 0, 1, &cx_gate()).unwrap();
                let dist = match cb.observe(h, ObserveMode::Dist, 0, 0).unwrap() {
                    ObserveResult::Dist(dist) => dist,
                    other => panic!("{other:?}"),
                };
                let p = |v: u64| dist.iter().find(|(k, _)| *k == v).map_or(0.0, |(_, p)| *p);
                let want = (theta / 2.0).sin().powi(2);
                assert!((p(0b11) - want).abs() < 0.04, "θ = {theta}: {dist:?}");
                assert!((p(0b00) - (1.0 - want)).abs() < 0.04, "θ = {theta}: {dist:?}");
                assert_eq!(p(0b01) + p(0b10), 0.0, "θ = {theta}: {dist:?}");
                if pass == 0 {
                    first.push(p(0b11));
                } else {
                    assert!((p(0b11) - first[k]).abs() < 0.06, "θ = {theta}");
                }
            }
            let hits = cb.pipeline.metrics().cache_hits;
            assert_eq!(hits, if pass == 0 { 0 } else { angles.len() as u64 });
        }
    }

    /// A unitary on a whole three-qubit register is synthesized and runs
    /// on the QPU: this one maps |001> to a phase times |110>.
    #[test]
    fn test_a_custom_three_qubit_unitary_runs() {
        let table = [3usize, 6, 0, 7, 1, 2, 5, 4];
        let mut u = vec![C64::ZERO; 64];
        for (col, &row) in table.iter().enumerate() {
            u[row * 8 + col] = C64::exp_i(0.4 * col as f64 - 1.0);
        }
        let x = [C64::ZERO, C64::ONE, C64::ONE, C64::ZERO];
        let mut cb = make_backend();
        let (h, _) = cb.prep(DistId::Zero, 3, false).unwrap();
        let (h, _) = cb.apply_single_gate(h, 2, &x).unwrap();
        let (h, _) = cb.apply_custom_unitary(h, &u, 8).unwrap();
        match cb.observe(h, ObserveMode::Dist, 0, 0).unwrap() {
            ObserveResult::Dist(dist) => assert_eq!(dist, [(0b110, 1.0)]),
            other => panic!("{other:?}"),
        }
    }

    /// The optimization level reaches the compiled circuit: X X is cancelled
    /// at Full and kept at Minimal.
    #[test]
    fn test_opt_level_reaches_the_circuit() {
        let depth = |level| {
            let mut cb = make_backend();
            cb.set_opt_level(level);
            let (h, _) = cb.prep(DistId::Zero, 1, false).unwrap();
            let x = [C64::ZERO, C64::ONE, C64::ONE, C64::ZERO];
            let (h, _) = cb.apply_single_gate(h, 0, &x).unwrap();
            let (h, _) = cb.apply_single_gate(h, 0, &x).unwrap();
            cb.observe(h, ObserveMode::Dist, 0, 0).unwrap();
            cb.metrics().circuit_depth
        };
        assert_eq!(depth(OptLevel::Full), 0);
        assert_eq!(depth(OptLevel::Minimal), 2);
    }

    /// A qubit measured mid-circuit, on a wire past the observed register's
    /// width, does not change the register's value: its classical bit used
    /// to be its wire's number, which shifted the register's bits.
    #[test]
    fn test_a_mid_circuit_measurement_leaves_the_observed_value() {
        let x = [C64::ZERO, C64::ONE, C64::ONE, C64::ZERO];
        let mut cb = make_backend();
        let (a, _) = cb.prep(DistId::Zero, 2, false).unwrap();
        let (b, _) = cb.prep(DistId::Zero, 2, false).unwrap();
        let (a, _) = cb.apply_single_gate(a, 0, &x).unwrap();
        let (b, _) = cb.apply_single_gate(b, 1, &x).unwrap();
        cb.measure_qubit(b, 1).unwrap();
        match cb.observe(a, ObserveMode::Dist, 0, 0).unwrap() {
            ObserveResult::Dist(dist) => assert_eq!(dist, [(0b10, 1.0)]),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn test_observe_dist_flushes_buffer() {
        let mut cb = make_backend();
        let (h, _) = cb.prep(DistId::Zero, 1, false).unwrap();
        let result = cb.observe(h, ObserveMode::Dist, 0, 0).unwrap();
        // Buffer should be cleared after observe
        assert!(cb.buffer.is_none(), "buffer should be None after observe");
        // Result should be Dist
        assert!(matches!(result, ObserveResult::Dist(_)));
    }

    #[test]
    fn test_observe_prob_from_shots() {
        let mut cb = make_backend();
        let (h, _) = cb.prep(DistId::Zero, 1, false).unwrap();
        // PROB mode on a |0⟩ state: P(|0⟩) should be close to 1.0
        let result = cb.observe(h, ObserveMode::Prob, 0, 0).unwrap();
        match result {
            ObserveResult::Prob(p) => assert!(p > 0.5, "P(|0⟩) should be high: {p}"),
            other => panic!("expected Prob, got {:?}", other),
        }
    }

    /// QPREPS amplitudes reach the device with their relative phase:
    /// (i, i)/sqrt(2) is |+> up to a global phase, so after H every shot reads
    /// 0. (Dropping the phase of alpha prepared (1, i)/sqrt(2), which reads 0
    /// half the time.)
    #[test]
    fn test_product_state_keeps_its_relative_phase() {
        let mut cb = make_backend();
        let (h, _) = cb.prep(DistId::Zero, 1, false).unwrap();
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let (h, _) = cb.prep_product_state(h, &[(C64(0.0, s), C64(0.0, s))]).unwrap();
        let (h, _) = cb.apply_single_gate(h, 0, &h_gate()).unwrap();
        match cb.observe(h, ObserveMode::Prob, 0, 0).unwrap() {
            ObserveResult::Prob(p) => assert!(p > 0.95, "P(|0>) = {}", p),
            other => panic!("expected Prob, got {:?}", other),
        }
    }

    // (test_observe_amp_returns_error removed: AMP mode was removed from the ISA.)

    #[test]
    fn test_handle_lifecycle_double_observe() {
        let mut cb = make_backend();
        let (h, _) = cb.prep(DistId::Zero, 1, false).unwrap();
        let _ = cb.observe(h, ObserveMode::Dist, 0, 0).unwrap();
        // Second observe on same (now invalid) handle should error
        // Need to create another buffer context for the handle to be checked
        let err = cb.observe(h, ObserveMode::Dist, 0, 0);
        assert!(err.is_err(), "Observing an already-consumed handle should error");
    }

    #[test]
    fn test_prep_from_amplitudes_unsupported() {
        let mut cb = make_backend();
        let amps = [C64(1.0, 0.0), C64(0.0, 0.0)];
        let err = cb.prep_from_amplitudes(&amps);
        assert!(err.is_err());
    }

    #[test]
    fn test_prep_mixed_unsupported() {
        let mut cb = make_backend();
        let amps = [C64(1.0, 0.0)];
        let err = cb.prep_mixed(&[(1.0, &amps)]);
        assert!(err.is_err());
    }

    #[test]
    fn test_state_inspection_returns_errors() {
        let mut cb = make_backend();
        let (h, _) = cb.prep(DistId::Zero, 1, false).unwrap();
        assert!(cb.purity(h).is_err());
        assert!(cb.is_pure(h).is_err());
        assert!(cb.diagonal_probabilities(h).is_err());
        assert!(cb.get_element(h, 0, 0).is_err());
        assert!(cb.amplitude(h, 0).is_err());
    }

    #[test]
    fn test_tensor_product_merges_wires() {
        let mut cb = make_backend();
        let (ha, _) = cb.prep(DistId::Zero, 1, false).unwrap();
        let (hb, _) = cb.prep(DistId::Zero, 1, false).unwrap();
        let (hc, res) = cb.tensor_product(ha, hb).unwrap();
        assert_eq!(res.num_qubits, 2);
        assert_eq!(cb.handle_num_qubits[&hc.0], 2);
        let wires = &cb.handle_wires[&hc.0];
        assert_eq!(wires.len(), 2);
    }

    #[test]
    fn test_clone_state_unevolved() {
        let mut cb = make_backend();
        let (h, _) = cb.prep(DistId::Zero, 1, false).unwrap();
        let h2 = cb.clone_state(h).unwrap();
        // Both handles should exist
        assert!(cb.handle_wires.contains_key(&h.0));
        assert!(cb.handle_wires.contains_key(&h2.0));
    }

    #[test]
    fn test_clone_state_evolved_errors() {
        let mut cb = make_backend();
        let (h, _) = cb.prep(DistId::Zero, 1, false).unwrap();
        let gate = h_gate();
        // The gate returns a new handle on the same wire and marks h evolved.
        cb.apply_single_gate(h, 0, &gate).unwrap();
        let err_h = cb.clone_state(h);
        assert!(err_h.is_err(), "Cloning an evolved handle must fail");
    }

    #[test]
    fn test_apply_in_place_keeps_the_handle() {
        // CircuitBackend uses the trait's default apply_in_place.
        let mut cb = make_backend();
        let (h, _) = cb.prep(DistId::Zero, 2, false).unwrap();
        let ops = [
            RegisterOp::SingleGate { qubit: 0, gate: Gate1q::H },
            RegisterOp::SingleGate { qubit: 1, gate: Gate1q::H },
        ];
        let result = cb.apply_in_place(h, &ops).unwrap();
        assert_eq!(result.num_qubits, 2);
        // The handle still names the register's wires, and no other handle
        // is left behind.
        assert_eq!(cb.handle_wires.keys().collect::<Vec<_>>(), vec![&h.0]);
        let buf = cb.buffer.as_ref().unwrap();
        assert_eq!(buf.ops.iter().filter(|op| matches!(op, Op::Gate1q(_))).count(), 2);
    }

    #[test]
    fn test_states_derived_from_an_evolved_state_cannot_be_cloned() {
        // The handle a gate, kernel, measurement or reset returns was not
        // marked evolved, so QSTORE/QLOAD of it re-prepared |0...0> on fresh
        // wires instead of refusing to clone.
        type Step = fn(&mut CircuitBackend<MockQpuBackend>, QRegHandle) -> QRegHandle;
        let steps: [(&str, Step); 4] = [
            ("gate", |cb, h| cb.apply_single_gate(h, 0, &h_gate()).unwrap().0),
            ("kernel", |cb, h| {
                let params =
                    KernelParams::Int { param0: 0, param1: 0, param2: None, cmem_data: vec![] };
                cb.apply_kernel(h, KernelId::Fourier, &params).unwrap().0
            }),
            ("measurement", |cb, h| cb.measure_qubit(h, 0).unwrap().0),
            ("reset", |cb, h| cb.reset_qubit(h, 0).unwrap().0),
        ];
        for (name, step) in steps {
            let mut cb = make_backend();
            let (h, _) = cb.prep(DistId::Uniform, 2, false).unwrap();
            let next = step(&mut cb, h);
            assert!(cb.clone_state(h).is_err(), "{}: source cloned", name);
            assert!(cb.clone_state(next).is_err(), "{}: result cloned", name);
        }
    }

    #[test]
    fn test_structured_gates_are_buffered_as_given() {
        // QROT's Rx(theta) used to arrive as a matrix and leave as U3.
        let mut cb = make_backend();
        let (h, _) = cb.prep(DistId::Zero, 2, false).unwrap();
        let rx = Gate1q::Rx(cqam_core::circuit_ir::Param::Resolved(1.0));
        let ops = [
            RegisterOp::SingleGate { qubit: 0, gate: rx },
            RegisterOp::TwoQubitGate { qubit_a: 0, qubit_b: 1, gate: Gate2q::Cz },
        ];
        cb.apply_in_place(h, &ops).unwrap();
        let buf = cb.buffer.as_ref().unwrap();
        assert!(matches!(&buf.ops[1], Op::Gate1q(g) if matches!(g.gate, Gate1q::Rx(_))));
        assert!(matches!(&buf.ops[2], Op::Gate2q(g) if matches!(g.gate, Gate2q::Cz)));
    }

    #[test]
    fn test_release_removes_handle() {
        let mut cb = make_backend();
        let (h, _) = cb.prep(DistId::Zero, 1, false).unwrap();
        cb.release(h);
        // Handle should no longer be valid
        assert!(!cb.handle_wires.contains_key(&h.0));
        // Operations on released handle should error
        let err = cb.apply_single_gate(h, 0, &h_gate());
        assert!(err.is_err());
    }

    #[test]
    fn test_num_qubits_and_dimension() {
        let mut cb = make_backend();
        let (h, _) = cb.prep(DistId::Zero, 3, false).unwrap();
        assert_eq!(cb.num_qubits(h).unwrap(), 3);
        assert_eq!(cb.dimension(h).unwrap(), 8);
    }

    #[test]
    fn test_max_qubits_delegates_to_qpu() {
        let cb = make_backend();
        // MockQpuBackend was created with max_qubits=8
        assert_eq!(cb.max_qubits(), 8);
    }

    #[test]
    fn test_circuit_backend_clone_empty_buffer() {
        let mut cb = make_backend();
        // Prep a register (creates a buffer) then observe (flushes it)
        let (h, _) = cb.prep(DistId::Zero, 1, false).unwrap();
        let _ = cb.observe(h, ObserveMode::Dist, 0, 0).unwrap();
        // Now buffer is None; clone should also have buffer None
        let cloned = cb.clone();
        assert!(cloned.buffer.is_none(), "cloned backend must have buffer: None");
    }

    #[test]
    fn test_only_a_workers_copy_drops_the_buffer() {
        let mut cb = make_backend();
        // Add some state: prep but do NOT observe (buffer is Some mid-circuit)
        let (_h, _) = cb.prep(DistId::Zero, 2, false).unwrap();
        assert!(cb.buffer.is_some());
        assert!(cb.fork_thread(1).buffer.is_none(), "a worker's copy must have buffer: None");
        assert!(cb.clone().buffer.is_some(), "a whole copy must keep the buffer");
    }

    #[test]
    fn test_circuit_backend_clone_independent() {
        let cb = make_backend();
        let mut cloned = cb.clone();
        // Cloned backend must be independently functional
        let (h, _) = cloned.prep(DistId::Zero, 1, false).unwrap();
        assert!(cloned.buffer.is_some());
        let _ = cloned.observe(h, ObserveMode::Dist, 0, 0).unwrap();
        assert!(cloned.buffer.is_none());
    }

    /// A recognized gate acts as its matrix, up to a global phase (a gate on
    /// a whole register): including diagonal and off-diagonal matrices, whose
    /// zero entries have no phase to read.
    #[test]
    fn test_recognized_gates_act_as_their_matrices() {
        let r = cqam_core::circuit_ir::Param::Resolved;
        let cases: Vec<[C64; 4]> = vec![
            rx_1_gate(),
            [C64::exp_i(2.5), C64::ZERO, C64::ZERO, C64::exp_i(-0.9)],
            Gate1q::Rz(r(std::f64::consts::PI / 3.0)).matrix().unwrap(),
            Gate1q::Rz(r(-1.234)).matrix().unwrap(),
            [C64::ZERO, C64::exp_i(0.3), C64::exp_i(-1.4), C64::ZERO],
            Gate1q::U3(r(0.7), r(1.9), r(-0.4)).matrix().unwrap().map(|z| C64::exp_i(0.6) * z),
        ];
        for m in cases {
            let got = recognize_gate1q(&m).matrix().unwrap();
            // got = e^{ig} m for one g: g from the largest entry.
            let k = (0..4).max_by(|&i, &j| m[i].norm().total_cmp(&m[j].norm())).unwrap();
            let g = got[k] * m[k].conj().scale(1.0 / m[k].norm_sq());
            for (x, y) in got.iter().zip(&m) {
                assert!((*x - g * *y).norm() < 1e-9, "{:?}: got {:?}", m, got);
            }
        }
    }

    #[test]
    fn test_recognize_gate1q_rx_becomes_u3() {
        // Rx(1.0) should no longer fall through to Custom; it should be U3.
        let mat = rx_1_gate();
        let gate = recognize_gate1q(&mat);
        assert!(
            matches!(gate, Gate1q::U3(_, _, _)),
            "Rx matrix should be recognized as U3, got {:?}",
            gate
        );
    }

    #[test]
    fn test_recognize_gate1q_rz_becomes_u3() {
        use std::f64::consts::PI;
        // Rz(pi/3): diagonal [e^{-i*pi/6}, e^{i*pi/6}]
        let angle = PI / 3.0;
        #[rustfmt::skip]
        let mat = [
            C64::exp_i(-angle / 2.0), C64::ZERO,
            C64::ZERO, C64::exp_i(angle / 2.0),
        ];
        let gate = recognize_gate1q(&mat);
        assert!(
            matches!(gate, Gate1q::U3(_, _, _)),
            "Rz matrix should be recognized as U3, got {:?}",
            gate
        );
    }

    #[test]
    fn test_recognize_gate1q_ry_becomes_u3() {
        use std::f64::consts::PI;
        // Ry(pi/5)
        let angle = PI / 5.0;
        let c = (angle / 2.0).cos();
        let s = (angle / 2.0).sin();
        let mat = [C64(c, 0.0), C64(-s, 0.0), C64(s, 0.0), C64(c, 0.0)];
        let gate = recognize_gate1q(&mat);
        assert!(
            matches!(gate, Gate1q::U3(_, _, _)),
            "Ry matrix should be recognized as U3, got {:?}",
            gate
        );
    }

    /// SAMPLE results of `count` fresh 3-qubit uniform registers.
    fn seeded_samples(seed: u64, count: usize) -> Vec<i64> {
        let mut cb = make_backend();
        cb.set_rng_seed(seed);
        (0..count)
            .map(|_| {
                let (h, _) = cb.prep(DistId::Uniform, 3, false).unwrap();
                match cb.observe(h, ObserveMode::Sample, 0, 0).unwrap() {
                    ObserveResult::Sample(v) => v,
                    other => panic!("expected a sample, got {:?}", other),
                }
            })
            .collect()
    }

    #[test]
    fn test_seeded_samples_advance_between_observes() {
        // Reseeding on every observe drew the same number each time.
        let samples = seeded_samples(7, 32);
        let distinct: HashSet<i64> = samples.iter().copied().collect();
        assert!(distinct.len() >= 4, "seeded samples barely vary: {:?}", samples);
        // Still reproducible for a given seed.
        assert_eq!(samples, seeded_samples(7, 32));
    }

    #[test]
    fn test_observe_with_no_shots_is_an_error() {
        let qpu = MockQpuBackend::with_config(
            ConnectivityGraph::all_to_all(8),
            NativeGateSet::Superconducting,
            8,
            MockCalibrationData::default(),
            Some(42),
        );
        let mut cb = CircuitBackend::new(qpu, ConvergenceCriterion::default(), 0);
        cb.set_rng_seed(1);
        for mode in [ObserveMode::Sample, ObserveMode::Dist, ObserveMode::Prob] {
            let (h, _) = cb.prep(DistId::Uniform, 1, false).unwrap();
            assert!(cb.observe(h, mode, 0, 0).is_err(), "{:?} with no shots", mode);
        }
    }

    /// A QPU that runs nothing and reports `counts` for every circuit.
    struct FixedCountsQpu {
        inner: MockQpuBackend,
        counts: Vec<(u64, u32)>,
    }

    impl QpuBackend for FixedCountsQpu {
        fn gate_set(&self) -> &NativeGateSet {
            self.inner.gate_set()
        }
        fn connectivity(&self) -> &ConnectivityGraph {
            self.inner.connectivity()
        }
        fn max_qubits(&self) -> u32 {
            self.inner.max_qubits()
        }
        fn compile(&self, circuit: &cqam_core::native_ir::Circuit) -> Result<(), CqamError> {
            self.inner.compile(circuit)
        }
        fn submit(
            &mut self,
            _circuit: &cqam_core::native_ir::Circuit,
            _convergence: &ConvergenceCriterion,
            _shot_budget: u32,
        ) -> Result<cqam_qpu::traits::RawResults, CqamError> {
            Ok(cqam_qpu::traits::RawResults {
                counts: self.counts.iter().copied().collect(),
                total_shots: self.counts.iter().map(|&(_, n)| n).sum(),
                metrics: Default::default(),
            })
        }
        fn poll_results(
            &self,
            _job_id: &str,
        ) -> Result<Option<cqam_qpu::traits::RawResults>, CqamError> {
            Ok(None)
        }
        fn calibration(&self) -> Result<Box<dyn CalibrationData>, CqamError> {
            self.inner.calibration()
        }
    }

    /// A mock QPU that counts its calibration fetches.
    struct CountingQpu {
        inner: MockQpuBackend,
        fetches: Arc<std::sync::atomic::AtomicU32>,
    }

    impl QpuBackend for CountingQpu {
        fn gate_set(&self) -> &NativeGateSet {
            self.inner.gate_set()
        }
        fn connectivity(&self) -> &ConnectivityGraph {
            self.inner.connectivity()
        }
        fn max_qubits(&self) -> u32 {
            self.inner.max_qubits()
        }
        fn compile(&self, circuit: &cqam_core::native_ir::Circuit) -> Result<(), CqamError> {
            self.inner.compile(circuit)
        }
        fn submit(
            &mut self,
            circuit: &cqam_core::native_ir::Circuit,
            convergence: &ConvergenceCriterion,
            shot_budget: u32,
        ) -> Result<cqam_qpu::traits::RawResults, CqamError> {
            self.inner.submit(circuit, convergence, shot_budget)
        }
        fn poll_results(
            &self,
            job_id: &str,
        ) -> Result<Option<cqam_qpu::traits::RawResults>, CqamError> {
            self.inner.poll_results(job_id)
        }
        fn calibration(&self) -> Result<Box<dyn CalibrationData>, CqamError> {
            self.fetches.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.calibration()
        }
    }

    /// The backend fetches the device's calibration once, for every
    /// compile.
    #[test]
    fn test_calibration_is_fetched_once() {
        let fetches = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let qpu = CountingQpu { inner: MockQpuBackend::new(), fetches: Arc::clone(&fetches) };
        let mut cb = CircuitBackend::new(qpu, ConvergenceCriterion::default(), 1000);
        cb.set_rng_seed(1);
        for n in 1..=3 {
            let (h, _) = cb.prep(DistId::Uniform, n, false).unwrap();
            cb.observe(h, ObserveMode::Dist, 0, 0).unwrap();
        }
        let (_h, _) = cb.prep(DistId::Uniform, 2, false).unwrap();
        cb.force_flush().unwrap();
        assert_eq!(cb.compile_metrics().cache_misses, 4);
        assert_eq!(fetches.load(std::sync::atomic::Ordering::Relaxed), 1);
    }

    #[test]
    fn test_outcomes_above_32_bits_are_kept() {
        // Dist keys were narrowed to u32, so 2^40 came back as 0.
        let outcome = 1u64 << 40;
        let inner = MockQpuBackend::with_config(
            ConnectivityGraph::all_to_all(48),
            NativeGateSet::Superconducting,
            48,
            MockCalibrationData::default(),
            Some(1),
        );
        let qpu = FixedCountsQpu { inner, counts: vec![(outcome, 100)] };
        let mut cb = CircuitBackend::new(qpu, ConvergenceCriterion::default(), 100);
        cb.set_rng_seed(3);
        let (h, _) = cb.prep(DistId::Zero, 41, false).unwrap();
        let dist = cb.observe(h, ObserveMode::Dist, 0, 0).unwrap();
        assert!(matches!(&dist, ObserveResult::Dist(d) if d == &[(outcome, 1.0)]), "{:?}", dist);
        let (h, _) = cb.prep(DistId::Zero, 41, false).unwrap();
        let sample = cb.observe(h, ObserveMode::Sample, 0, 0).unwrap();
        assert!(matches!(sample, ObserveResult::Sample(v) if v == outcome as i64), "{:?}", sample);
    }

    #[test]
    fn test_samples_follow_the_counts() {
        // 0 is a third of the shots. A draw of `u32 % total` would land
        // below 2^30 half the time, as the top quarter of u32 wraps there.
        let inner = MockQpuBackend::with_config(
            ConnectivityGraph::all_to_all(8),
            NativeGateSet::Superconducting,
            8,
            MockCalibrationData::default(),
            Some(1),
        );
        let qpu = FixedCountsQpu { inner, counts: vec![(0, 1 << 30), (1, 1 << 31)] };
        let mut cb = CircuitBackend::new(qpu, ConvergenceCriterion::default(), 100);
        cb.set_rng_seed(5);
        let draws = 600;
        let zeros = (0..draws)
            .filter(|_| {
                let (h, _) = cb.prep(DistId::Zero, 1, false).unwrap();
                matches!(
                    cb.observe(h, ObserveMode::Sample, 0, 0).unwrap(),
                    ObserveResult::Sample(0)
                )
            })
            .count();
        let share = zeros as f64 / draws as f64;
        assert!((0.27..0.40).contains(&share), "0 drawn {} of {} times", zeros, draws);
    }

    /// A sample is one shot: a draw from the outcomes' distribution, which
    /// is all the mode asks for. It ran the whole adaptive loop (up to the
    /// shot budget) to pick one outcome from the counts. It estimates
    /// nothing, so it is not counted as an estimate that did not converge.
    #[test]
    fn test_a_sample_takes_one_shot() {
        let mut cb = make_backend();
        cb.set_rng_seed(4);
        let (h, _) = cb.prep(DistId::Uniform, 3, false).unwrap();
        let sample = cb.observe(h, ObserveMode::Sample, 0, 0).unwrap();
        assert!(matches!(sample, ObserveResult::Sample(0..=7)), "{sample:?}");
        assert_eq!(cb.metrics().shots_used, 1);
        assert_eq!(cb.observation_count(), ObservationCount { observed: 1, unconverged: 0 });
    }

    /// PROB asks for one probability, and its shots stop when that one
    /// estimate converges: about 1050 for 1/8 at the default +-0.02, where
    /// the whole 3-qubit distribution needs about 2050.
    #[test]
    fn test_prob_converges_on_its_target_alone() {
        let shots = |mode: ObserveMode| {
            let mut cb = make_backend();
            cb.shot_budget = 8192;
            cb.set_rng_seed(9);
            let (h, _) = cb.prep(DistId::Uniform, 3, false).unwrap();
            let result = cb.observe(h, mode, 5, 0).unwrap();
            assert_eq!(cb.observation_count().unconverged, 0, "{result:?}");
            cb.metrics().shots_used
        };
        let prob = shots(ObserveMode::Prob);
        assert!((900..1500).contains(&prob), "prob took {prob} shots");
        assert!(shots(ObserveMode::Dist) > 1800);
    }

    /// The distribution of a fresh 3-qubit uniform register, observed on a
    /// mock QPU seeded from entropy, after `set_rng_seed(seed)` and, if
    /// given, `fork_rng(thread)`.
    fn uniform_dist(seed: u64, thread: Option<u16>) -> Vec<(u64, f64)> {
        let qpu = MockQpuBackend::with_config(
            ConnectivityGraph::all_to_all(8),
            NativeGateSet::Superconducting,
            8,
            MockCalibrationData::default(),
            None,
        );
        let mut cb = CircuitBackend::new(qpu, ConvergenceCriterion::default(), 300);
        cb.set_rng_seed(seed);
        if let Some(thread) = thread {
            cb.fork_rng(thread);
        }
        let (h, _) = cb.prep(DistId::Uniform, 3, false).unwrap();
        match cb.observe(h, ObserveMode::Dist, 0, 0).unwrap() {
            ObserveResult::Dist(dist) => dist,
            other => panic!("expected a distribution, got {other:?}"),
        }
    }

    /// The seed fixes the QPU's sampling too: the mock's own generator,
    /// seeded from entropy, made every seeded run's distributions differ.
    #[test]
    fn test_a_seed_fixes_the_qpu_samples() {
        assert_eq!(uniform_dist(5, None), uniform_dist(5, None));
        assert_ne!(uniform_dist(5, None), uniform_dist(6, None));
    }

    /// Forked threads sample the QPU on streams of their own: each had a
    /// copy of the parent's mock generator and drew what the others drew.
    #[test]
    fn test_forked_copies_sample_the_qpu_apart() {
        assert_eq!(uniform_dist(5, Some(1)), uniform_dist(5, Some(1)));
        assert_ne!(uniform_dist(5, Some(1)), uniform_dist(5, Some(2)));
    }

    #[test]
    fn test_forked_copies_draw_different_samples() {
        let mut parent = make_backend();
        parent.set_rng_seed(7);
        let draws = |thread_id: u16| -> Vec<i64> {
            let mut cb = parent.clone();
            cb.fork_rng(thread_id);
            (0..16)
                .map(|_| {
                    let (h, _) = cb.prep(DistId::Uniform, 3, false).unwrap();
                    match cb.observe(h, ObserveMode::Sample, 0, 0).unwrap() {
                        ObserveResult::Sample(v) => v,
                        other => panic!("expected a sample, got {:?}", other),
                    }
                })
                .collect()
        };
        let (a, b) = (draws(0), draws(1));
        assert_ne!(a, b, "forked threads drew the same samples");
        assert_eq!(a, draws(0));
    }

    #[test]
    fn test_a_copy_keeps_the_pending_circuit() {
        let mut cb = make_backend();
        let (h, _) = cb.prep(DistId::Zero, 1, false).unwrap();
        let x = [C64::ZERO, C64::ONE, C64::ONE, C64::ZERO];
        let (h, _) = cb.apply_single_gate(h, 0, &x).unwrap();
        let mut copy = cb.clone();
        for (who, backend) in [("copy", &mut copy), ("original", &mut cb)] {
            let result = backend.observe(h, ObserveMode::Dist, 0, 0);
            assert!(
                matches!(&result, Ok(ObserveResult::Dist(d)) if d == &[(1, 1.0)]),
                "{}: {:?}",
                who,
                result
            );
        }
    }

    #[test]
    fn test_a_threads_backend_starts_with_no_circuit() {
        // Thread 0 holds a prepared register (stored in QMEM, say) at HFORK.
        let qpu = MockQpuBackend::with_config(
            ConnectivityGraph::all_to_all(2),
            NativeGateSet::Superconducting,
            2,
            MockCalibrationData::default(),
            Some(42),
        );
        let mut parent = CircuitBackend::new(qpu, ConvergenceCriterion::default(), 100);
        let (stored, _) = parent.prep(DistId::Zero, 2, false).unwrap();

        let mut worker = parent.fork_thread(1);
        assert!(worker.num_qubits(stored).is_err(), "the worker has thread 0's register");
        // The worker's register takes the device's two qubits, not two more.
        let (h, _) = worker.prep(DistId::Zero, 2, false).unwrap();
        let result = worker.observe(h, ObserveMode::Dist, 0, 0);
        assert!(matches!(&result, Ok(ObserveResult::Dist(d)) if d == &[(0, 1.0)]), "{:?}", result);
        assert_eq!(parent.num_qubits(stored).unwrap(), 2);
    }

    #[test]
    fn test_a_register_keeps_its_gates_when_another_is_observed() {
        let mut cb = make_backend();
        let (a, _) = cb.prep(DistId::Zero, 2, false).unwrap();
        let (b, _) = cb.prep(DistId::Zero, 2, false).unwrap();
        let (b, _) = cb.apply_single_gate(b, 0, &X_MAT).unwrap();
        let (b, _) = cb.apply_single_gate(b, 1, &X_MAT).unwrap();

        let result = cb.observe(a, ObserveMode::Dist, 0, 0);
        assert!(matches!(&result, Ok(ObserveResult::Dist(d)) if d == &[(0, 1.0)]), "{:?}", result);
        let result = cb.observe(b, ObserveMode::Dist, 0, 0);
        assert!(matches!(&result, Ok(ObserveResult::Dist(d)) if d == &[(3, 1.0)]), "{:?}", result);
    }

    #[test]
    fn test_an_observation_runs_its_register_alone() {
        // Two 5-qubit registers on an 8-qubit device: each job needs 5.
        let mut cb = make_backend();
        let (a, _) = cb.prep(DistId::Zero, 5, false).unwrap();
        let (b, _) = cb.prep(DistId::Zero, 5, false).unwrap();
        let (b, _) = cb.apply_single_gate(b, 4, &X_MAT).unwrap();

        let result = cb.observe(b, ObserveMode::Dist, 0, 0);
        assert!(matches!(&result, Ok(ObserveResult::Dist(d)) if d == &[(1, 1.0)]), "{:?}", result);
        let result = cb.observe(a, ObserveMode::Dist, 0, 0);
        assert!(matches!(&result, Ok(ObserveResult::Dist(d)) if d == &[(0, 1.0)]), "{:?}", result);
    }
}
