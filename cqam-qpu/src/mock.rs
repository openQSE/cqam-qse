//! Mock QPU backend for testing the compilation pipeline.
//!
//! `MockQpuBackend` implements `QpuBackend` using a standalone statevector
//! simulator that depends only on `C64` from `cqam-core`. It does NOT depend
//! on `cqam-sim`, avoiding a circular dependency.
//!
//! Enable with `features = ["mock"]` in Cargo.toml.

use rand::Rng as _;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeMap;
use std::hash::Hash;
use std::sync::{Arc, Mutex, MutexGuard};

use cqam_core::circuit_ir::{self, MicroProgram, QWire};
use cqam_core::complex::C64;
use cqam_core::error::CqamError;
use cqam_core::gate_sim::{apply_1q, apply_2q, qubit_mask};
use cqam_core::instruction::DistId;
use cqam_core::lru::{CacheLimits, CacheStats, ExactKey, Lru, MIB};
use cqam_core::native_ir::{self, NativeGateSet, Op};
use cqam_core::sampling::Cdf;

use crate::adaptive::{self, Batch};
use crate::traits::{
    CalibrationData, ConnectivityGraph, ConvergenceCriterion, QpuBackend, QpuMetrics, RawResults,
};

// =============================================================================
// MockCalibrationData
// =============================================================================

/// Calibration data for MockQpuBackend. Uniform across all qubits.
#[derive(Debug, Clone)]
pub struct MockCalibrationData {
    /// T1 relaxation time (seconds). Default: 100 us.
    pub t1: f64,
    /// T2 dephasing time (seconds). Default: 50 us.
    pub t2: f64,
    /// Single-qubit gate error rate. Default: 1e-3.
    pub single_gate_error: f64,
    /// Two-qubit gate error rate. Default: 1e-2.
    pub two_gate_error: f64,
    /// Readout error rate. Default: 1e-2.
    pub readout_error: f64,
    /// Single-qubit gate time (seconds). Default: 35 ns.
    pub single_gate_time: f64,
    /// Two-qubit gate time (seconds). Default: 300 ns.
    pub two_gate_time: f64,
}

impl Default for MockCalibrationData {
    fn default() -> Self {
        Self {
            t1: 100e-6,
            t2: 50e-6,
            single_gate_error: 1e-3,
            two_gate_error: 1e-2,
            readout_error: 1e-2,
            single_gate_time: 35e-9,
            two_gate_time: 300e-9,
        }
    }
}

impl CalibrationData for MockCalibrationData {
    fn t1(&self, _qubit: u32) -> f64 {
        self.t1
    }
    fn t2(&self, _qubit: u32) -> f64 {
        self.t2
    }
    fn single_gate_error(&self, _qubit: u32) -> f64 {
        self.single_gate_error
    }
    fn two_gate_error(&self, _qubit_a: u32, _qubit_b: u32) -> f64 {
        self.two_gate_error
    }
    fn readout_error(&self, _qubit: u32) -> f64 {
        self.readout_error
    }
    fn single_gate_time(&self) -> f64 {
        self.single_gate_time
    }
    fn two_gate_time(&self) -> f64 {
        self.two_gate_time
    }

    fn estimate_circuit_fidelity(&self, circuit: &native_ir::Circuit) -> f64 {
        let g1 = circuit.gate1q_count();
        let g2 = circuit.gate2q_count();
        let m = circuit.ops.iter().filter(|op| matches!(op, Op::Measure(_))).count();
        (1.0 - self.single_gate_error).powi(g1 as i32)
            * (1.0 - self.two_gate_error).powi(g2 as i32)
            * (1.0 - self.readout_error).powi(m as i32)
    }
}

// =============================================================================
// MockQpuBackend
// =============================================================================

/// A mock QPU backend for pipeline testing.
///
/// Executes circuits using standalone statevector simulation (no dependency
/// on cqam-sim). Supports deterministic output via seeded RNG.
pub struct MockQpuBackend {
    connectivity: ConnectivityGraph,
    gate_set: NativeGateSet,
    max_qubits: u32,
    calibration: MockCalibrationData,
    rng: ChaCha8Rng,
    /// It runs dynamic circuits ([`QpuBackend::submit_dynamic`]).
    dynamic: bool,
    /// The outcome distributions of circuits and dynamic programs run so
    /// far, by the exact circuit or program, shared with clones (`hfork`
    /// workers' backends). A distribution is computed deterministically,
    /// and every submission draws its own shots from it, so running a
    /// circuit again from here gives what simulating it anew would.
    distributions: Arc<Mutex<Lru<ExactKey, Arc<Distribution>>>>,
}

/// How many outcome distributions the mock keeps, and in how many bytes.
pub const DISTRIBUTION_CACHE: CacheLimits = CacheLimits::new(16, 64 * MIB);

/// An outcome distribution, ready to sample: its CDF, and for a dynamic
/// program the outcome each index of the CDF stands for (a circuit's
/// index is its outcome).
#[derive(Debug)]
struct Distribution {
    cdf: Cdf,
    outcomes: Option<Vec<u64>>,
}

impl Distribution {
    /// The bytes it holds, for the cache's byte limit, with `entries`
    /// weights.
    fn size(&self, entries: usize) -> usize {
        let outcomes = self.outcomes.as_ref().map_or(0, |o| o.len() * size_of::<u64>());
        size_of::<Self>() + entries * size_of::<f64>() + outcomes
    }
}

impl MockQpuBackend {
    /// Create a default mock backend: all-to-all(27), Superconducting, 27 qubits.
    pub fn new() -> Self {
        Self::with_config(
            ConnectivityGraph::all_to_all(27),
            NativeGateSet::Superconducting,
            27,
            MockCalibrationData::default(),
            None,
        )
    }

    /// Create a mock backend with explicit configuration.
    pub fn with_config(
        connectivity: ConnectivityGraph,
        gate_set: NativeGateSet,
        max_qubits: u32,
        calibration: MockCalibrationData,
        seed: Option<u64>,
    ) -> Self {
        let rng = match seed {
            Some(s) => ChaCha8Rng::seed_from_u64(s),
            None => ChaCha8Rng::from_entropy(),
        };
        Self {
            connectivity,
            gate_set,
            max_qubits,
            calibration,
            rng,
            dynamic: false,
            distributions: Arc::new(Mutex::new(Lru::new(DISTRIBUTION_CACHE))),
        }
    }

    /// Let the mock run dynamic circuits (gates conditioned on mid-circuit
    /// outcomes), as a device with real-time classical control does. Off by
    /// default: a device without it is the common case.
    pub fn set_dynamic_circuits(&mut self, on: bool) {
        self.dynamic = on;
    }

    /// The distribution cache. A panic elsewhere leaves it consistent:
    /// every change to it is a single call.
    fn distributions(&self) -> MutexGuard<'_, Lru<ExactKey, Arc<Distribution>>> {
        self.distributions.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The distribution of what `key` stands for: cached, or computed by
    /// `compute` (its CDF's weights, and the outcomes they stand for if
    /// not their indices) and cached. The lock is not held while
    /// computing, so workers simulate in parallel.
    fn distribution(
        &self,
        key: ExactKey,
        compute: impl FnOnce() -> Result<(Vec<f64>, Option<Vec<u64>>), CqamError>,
    ) -> Result<Arc<Distribution>, CqamError> {
        if let Some(found) = self.distributions().get(&key) {
            return Ok(Arc::clone(found));
        }
        let (weights, outcomes) = compute()?;
        let cdf = Cdf::new(weights.iter().copied());
        let distribution = Arc::new(Distribution { cdf, outcomes });
        let size = key.size() + distribution.size(weights.len());
        self.distributions().insert(key, Arc::clone(&distribution), size);
        Ok(distribution)
    }
}

impl Default for MockQpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for MockQpuBackend {
    fn clone(&self) -> Self {
        Self {
            connectivity: self.connectivity.clone(),
            gate_set: self.gate_set.clone(),
            max_qubits: self.max_qubits,
            calibration: self.calibration.clone(),
            rng: self.rng.clone(),
            dynamic: self.dynamic,
            distributions: Arc::clone(&self.distributions),
        }
    }
}

impl QpuBackend for MockQpuBackend {
    fn gate_set(&self) -> &NativeGateSet {
        &self.gate_set
    }

    fn connectivity(&self) -> &ConnectivityGraph {
        &self.connectivity
    }

    fn max_qubits(&self) -> u32 {
        self.max_qubits
    }

    fn compile(&self, circuit: &native_ir::Circuit) -> Result<(), CqamError> {
        // Validate qubit count
        if circuit.num_physical_qubits > self.max_qubits {
            return Err(CqamError::QpuQubitAllocationFailed {
                required: circuit.num_physical_qubits,
                available: self.max_qubits,
            });
        }

        // Validate connectivity: every Gate2q must reference a connected pair
        for op in &circuit.ops {
            if let Op::Gate2q(g) = op {
                let a = g.qubit_a.0;
                let b = g.qubit_b.0;
                if !self.connectivity.are_connected(a, b) {
                    return Err(CqamError::QpuUnsupportedOperation {
                        operation: "compile".to_string(),
                        detail: format!(
                            "qubits {} and {} are not connected in the device topology",
                            a, b
                        ),
                    });
                }
            }
        }

        Ok(())
    }

    fn submit(
        &mut self,
        circuit: &native_ir::Circuit,
        convergence: &ConvergenceCriterion,
        shot_budget: u32,
    ) -> Result<RawResults, CqamError> {
        // 1. Validate
        self.compile(circuit)?;

        // 2-4. Evolve |0...0> and get the distribution of classical
        // outcomes, unless this circuit ran before.
        let key = ExactKey::of(|e| {
            0u8.hash(e);
            circuit.encode(e);
        });
        let distribution = self.distribution(key, || Ok((outcome_distribution(circuit)?, None)))?;

        // 5. Adaptive shot sampling: each job is a draw of its shots.
        let rng = &mut self.rng;
        let run = adaptive::run(convergence, shot_budget, |shots| {
            Ok(Batch { counts: sample_bitstrings(&distribution.cdf, shots, rng), shots })
        })?;
        let (counts, shots_used) = (run.counts, run.shots);

        // 6. Construct RawResults
        let estimated_fidelity = self.calibration.estimate_circuit_fidelity(circuit);

        Ok(RawResults {
            counts,
            total_shots: shots_used,
            metrics: QpuMetrics {
                circuit_depth: circuit.depth,
                swap_count: circuit.swap_count,
                shots_used,
                batches: run.batches,
                converged: run.converged,
                wall_time_secs: 0.0,
                estimated_cost: None,
                physical_qubits_used: circuit.num_physical_qubits,
                estimated_fidelity,
                ..QpuMetrics::default()
            },
        })
    }

    fn poll_results(&self, _job_id: &str) -> Result<Option<RawResults>, CqamError> {
        Err(CqamError::QpuUnsupportedOperation {
            operation: "poll_results".to_string(),
            detail: "MockQpuBackend executes synchronously".to_string(),
        })
    }

    fn calibration(&self) -> Result<Box<dyn CalibrationData>, CqamError> {
        Ok(Box::new(self.calibration.clone()))
    }

    fn set_seed(&mut self, seed: u64) {
        self.rng = ChaCha8Rng::seed_from_u64(seed);
    }

    fn dynamic_circuits(&self) -> bool {
        self.dynamic
    }

    fn set_cache_limits(&mut self, limits: CacheLimits) {
        self.distributions().set_limits(limits);
    }

    fn cache_stats(&self) -> Option<(&'static str, CacheStats)> {
        Some(("the mock QPU's distributions", self.distributions().stats()))
    }

    fn submit_dynamic(
        &mut self,
        program: &MicroProgram,
        convergence: &ConvergenceCriterion,
        shot_budget: u32,
    ) -> Result<RawResults, CqamError> {
        if !self.dynamic {
            return Err(CqamError::QpuUnsupportedOperation {
                operation: "submit_dynamic".to_string(),
                detail: "this mock runs no dynamic circuits (the dynamic one does)".to_string(),
            });
        }
        if program.num_wires > self.max_qubits {
            return Err(CqamError::QpuQubitAllocationFailed {
                required: program.num_wires,
                available: self.max_qubits,
            });
        }
        let key = ExactKey::of(|e| {
            1u8.hash(e);
            program.encode(e);
        });
        let distribution = self.distribution(key, || {
            let outcomes = dynamic_outcome_distribution(program)?;
            let weights = outcomes.iter().map(|&(_, p)| p).collect();
            Ok((weights, Some(outcomes.into_iter().map(|(k, _)| k).collect())))
        })?;
        let outcomes = distribution.outcomes.as_deref().unwrap_or_default();
        let rng = &mut self.rng;
        let run = adaptive::run(convergence, shot_budget, |shots| {
            let drawn = sample_bitstrings(&distribution.cdf, shots, rng);
            let counts = drawn.into_iter().map(|(k, c)| (outcomes[k as usize], c)).collect();
            Ok(Batch { counts, shots })
        })?;
        Ok(RawResults {
            counts: run.counts,
            total_shots: run.shots,
            metrics: QpuMetrics {
                circuit_depth: 0,
                swap_count: 0,
                shots_used: run.shots,
                batches: run.batches,
                converged: run.converged,
                wall_time_secs: 0.0,
                estimated_cost: None,
                physical_qubits_used: program.num_wires,
                estimated_fidelity: 1.0,
                ..QpuMetrics::default()
            },
        })
    }
}

// =============================================================================
// Gate matrices
// =============================================================================

// =============================================================================
// Evolution with mid-circuit measurement and reset
// =============================================================================

/// Largest number of amplitudes held across all branches at once.
const MAX_BRANCH_AMPLITUDES: usize = 1 << 24;

/// One outcome history of the circuit's mid-circuit measurements and resets:
/// its probability, the normalised state after it, and the classical bits it
/// recorded.
struct Branch {
    weight: f64,
    sv: Vec<C64>,
    bits: u64,
}

/// Whether `op` acts on `qubit` (a barrier does not).
fn acts_on(op: &Op, qubit: u32) -> bool {
    match op {
        Op::Gate1q(g) => g.qubit.0 == qubit,
        Op::Gate2q(g) => g.qubit_a.0 == qubit || g.qubit_b.0 == qubit,
        Op::Measure(m) => m.qubit.0 == qubit,
        Op::Reset(r) => r.qubit.0 == qubit,
        Op::Barrier(_) => false,
    }
}

/// The exact probability of each classical outcome of `circuit`, run from
/// |0...0>.
///
/// Classical bit `c` is bit `c` of the outcome (value `2^c`), as
/// [`RawResults::counts`] has it. A circuit with no `Measure` ops reads each
/// qubit `q` into classical bit `q`.
///
/// A measurement that nothing acts on afterwards is read from the final state.
/// Any other measurement, and every reset, splits each branch by its outcome:
/// a reset then flips a |1> outcome back to |0>, and a measurement records
/// its outcome in the branch's classical bits.
fn outcome_distribution(circuit: &native_ir::Circuit) -> Result<Vec<f64>, CqamError> {
    let n = circuit.num_physical_qubits;
    let dim = 1usize << n;
    let ops = &circuit.ops;

    let mut measures: Vec<(u32, u32)> = Vec::new();
    for op in ops {
        if let Op::Measure(m) = op {
            if m.clbit >= 64 {
                return Err(CqamError::QpuUnsupportedOperation {
                    operation: "submit".to_string(),
                    detail: format!("classical bit {} exceeds 63", m.clbit),
                });
            }
            measures.push((m.qubit.0, m.clbit));
        }
    }
    let n_cbits = measures.iter().map(|&(_, c)| c + 1).max().unwrap_or(0);
    let clbit_mask = |clbit: u32| 1u64 << clbit;
    let terminal: Vec<bool> = ops
        .iter()
        .enumerate()
        .map(|(i, op)| match op {
            Op::Measure(m) => !ops[i + 1..].iter().any(|later| acts_on(later, m.qubit.0)),
            _ => false,
        })
        .collect();

    let mut initial = vec![C64::ZERO; dim];
    initial[0] = C64::ONE;
    let mut branches = vec![Branch { weight: 1.0, sv: initial, bits: 0 }];

    for (i, op) in ops.iter().enumerate() {
        match op {
            Op::Gate1q(g) => {
                let mat = g.gate.matrix();
                for b in &mut branches {
                    apply_1q(&mut b.sv, qubit_mask(n as usize, g.qubit.0 as usize), &mat);
                }
            }
            Op::Gate2q(g) => {
                let mat = g.gate.matrix();
                for b in &mut branches {
                    let (a, c) = (g.qubit_a.0 as usize, g.qubit_b.0 as usize);
                    apply_2q(&mut b.sv, qubit_mask(n as usize, a), qubit_mask(n as usize, c), &mat);
                }
            }
            Op::Barrier(_) => {}
            Op::Measure(_) if terminal[i] => {}
            Op::Measure(m) => {
                branches = split_branches(branches, n, m.qubit.0, Some(clbit_mask(m.clbit)), false);
            }
            Op::Reset(r) => {
                branches = split_branches(branches, n, r.qubit.0, None, true);
            }
        }
        if branches.len().saturating_mul(dim) > MAX_BRANCH_AMPLITUDES {
            return Err(CqamError::QpuUnsupportedOperation {
                operation: "submit".to_string(),
                detail: format!(
                    "mid-circuit measurements and resets split the mock's state into {} branches of {} amplitudes (limit {} amplitudes)",
                    branches.len(),
                    dim,
                    MAX_BRANCH_AMPLITUDES
                ),
            });
        }
    }

    if measures.is_empty() {
        // No Measure ops: qubit q is classical bit q. The state index has
        // qubit q at bit n-1-q, so the outcome is its bits reversed.
        let mut probs = vec![0.0f64; dim];
        for b in &branches {
            for (state_idx, a) in b.sv.iter().enumerate() {
                let outcome = (state_idx as u64).reverse_bits().checked_shr(64 - n).unwrap_or(0);
                probs[outcome as usize] += b.weight * a.norm_sq();
            }
        }
        return Ok(probs);
    }

    // The marginal over the classical bits: recorded bits from mid-circuit
    // measurements, terminal measurements read from the final state. Only the
    // measured qubits count, so ancillas added by decomposition do not show.
    let terminal_measures: Vec<(u32, u32)> = ops
        .iter()
        .zip(&terminal)
        .filter_map(|(op, &t)| match op {
            Op::Measure(m) if t => Some((m.qubit.0, m.clbit)),
            _ => None,
        })
        .collect();
    let mut probs = vec![0.0f64; 1usize << n_cbits];
    for b in &branches {
        for (state_idx, a) in b.sv.iter().enumerate() {
            let p = b.weight * a.norm_sq();
            if p == 0.0 {
                continue;
            }
            let mut classical = b.bits;
            for &(phys_q, clbit) in &terminal_measures {
                // Big-endian: qubit phys_q is bit (n-1-phys_q) of the index.
                let mask = clbit_mask(clbit);
                if (state_idx >> (n - 1 - phys_q)) & 1 != 0 {
                    classical |= mask;
                } else {
                    classical &= !mask;
                }
            }
            probs[classical as usize] += p;
        }
    }
    Ok(probs)
}

/// The classical outcomes of `program`, a dynamic circuit at the
/// standard-gate level, run from |0...0>, with their exact probabilities
/// (those above zero, in increasing order).
///
/// Classical bits are numbered in program order: a `MeasQubit` takes the
/// next one; a `Measure` of k wires the next k, its wire i bit k-1-i (as
/// native mapping numbers them). A `Conditioned` gate applies on the
/// branches where its measurement's bit is 1. A measurement nothing acts
/// on afterwards is read from the final state; any other, and every reset,
/// splits each branch by its outcome.
///
/// # Errors
///
/// `QpuUnsupportedOperation` for an op not decomposed to standard gates, a
/// gate with a symbolic parameter, a condition on no earlier measurement,
/// more than 64 classical bits, or too many branches.
fn dynamic_outcome_distribution(program: &MicroProgram) -> Result<Vec<(u64, f64)>, CqamError> {
    use circuit_ir::Op as L;
    let unsupported = |detail: String| CqamError::QpuUnsupportedOperation {
        operation: "submit_dynamic".to_string(),
        detail,
    };
    let n = program.num_wires;
    let dim = 1usize << n;
    let ops = &program.ops;
    let touches = |op: &L, w: QWire| match op {
        L::Gate1q(g) => g.wire == w,
        L::Gate2q(g) => g.wire_a == w || g.wire_b == w,
        L::MeasQubit { wire } => *wire == w,
        L::Reset(r) => r.wire == w,
        L::Prep(p) => p.wires.contains(&w),
        L::Measure(o) => o.wires.contains(&w),
        L::Conditioned(c) => c.target == w,
        _ => false,
    };

    // Each op's first classical bit, and each (wire, nth) measurement's.
    let mut base = Vec::with_capacity(ops.len());
    let mut measured: std::collections::HashMap<(QWire, u32), u32> =
        std::collections::HashMap::new();
    let mut nth: std::collections::HashMap<QWire, u32> = std::collections::HashMap::new();
    let mut next = 0u32;
    for op in ops {
        base.push(next);
        match op {
            L::MeasQubit { wire } => {
                let k = nth.entry(*wire).or_default();
                measured.insert((*wire, *k), next);
                *k += 1;
                next += 1;
            }
            L::Measure(o) => next += o.wires.len() as u32,
            _ => {}
        }
    }
    if next > 64 {
        return Err(unsupported(format!("{next} classical bits (at most 64)")));
    }
    let terminal: Vec<bool> = ops
        .iter()
        .enumerate()
        .map(|(i, op)| match op {
            L::Measure(o) => {
                !ops[i + 1..].iter().any(|later| o.wires.iter().any(|&w| touches(later, w)))
            }
            _ => false,
        })
        .collect();
    let bit = |c: u32| 1u64 << c;

    let mut initial = vec![C64::ZERO; dim];
    initial[0] = C64::ONE;
    let mut branches = vec![Branch { weight: 1.0, sv: initial, bits: 0 }];
    let matrix1 = |gate: &circuit_ir::Gate1q| {
        gate.matrix().ok_or_else(|| unsupported(format!("{gate:?} has a symbolic parameter")))
    };
    for (i, op) in ops.iter().enumerate() {
        match op {
            L::Gate1q(g) => {
                let m = matrix1(&g.gate)?;
                for b in &mut branches {
                    apply_1q(&mut b.sv, qubit_mask(n as usize, g.wire.0 as usize), &m);
                }
            }
            L::Gate2q(g) => {
                let m = g.gate.matrix();
                let (a, c) = (g.wire_a.0 as usize, g.wire_b.0 as usize);
                for b in &mut branches {
                    apply_2q(&mut b.sv, qubit_mask(n as usize, a), qubit_mask(n as usize, c), &m);
                }
            }
            L::Conditioned(c) => {
                let clbit = *measured
                    .get(&(c.control, c.nth))
                    .filter(|&&clbit| clbit < base[i])
                    .ok_or_else(|| unsupported("a condition on no earlier measurement".into()))?;
                let m = matrix1(&c.gate)?;
                for b in branches.iter_mut().filter(|b| b.bits & bit(clbit) != 0) {
                    apply_1q(&mut b.sv, qubit_mask(n as usize, c.target.0 as usize), &m);
                }
            }
            L::MeasQubit { wire } => {
                branches = split_branches(branches, n, wire.0, Some(bit(base[i])), false);
            }
            L::Reset(r) => branches = split_branches(branches, n, r.wire.0, None, true),
            L::Prep(p) if p.dist == DistId::Zero => {
                for w in &p.wires {
                    branches = split_branches(branches, n, w.0, None, true);
                }
            }
            L::Measure(_) if terminal[i] => {}
            L::Measure(o) => {
                let k = o.wires.len() as u32;
                for (j, w) in o.wires.iter().enumerate() {
                    let clbit = base[i] + k - 1 - j as u32;
                    branches = split_branches(branches, n, w.0, Some(bit(clbit)), false);
                }
            }
            L::Barrier(_) | L::GlobalPhase(_) => {}
            L::Prep(_) | L::Kernel(_) | L::CustomUnitary { .. } | L::PrepProduct(_) => {
                return Err(unsupported(format!("{op:?} is not decomposed to standard gates")));
            }
        }
        if branches.len().saturating_mul(dim) > MAX_BRANCH_AMPLITUDES {
            return Err(unsupported(format!(
                "mid-circuit measurements and resets split the mock's state into {} branches \
                 of {} amplitudes (limit {} amplitudes)",
                branches.len(),
                dim,
                MAX_BRANCH_AMPLITUDES
            )));
        }
    }

    // Terminal measurements read from the final state: (wire, clbit).
    let reads: Vec<(u32, u32)> = ops
        .iter()
        .enumerate()
        .filter(|&(i, _)| terminal[i])
        .flat_map(|(i, op)| match op {
            L::Measure(o) => {
                let k = o.wires.len() as u32;
                o.wires.iter().enumerate().map(|(j, w)| (w.0, base[i] + k - 1 - j as u32)).collect()
            }
            _ => Vec::new(),
        })
        .collect();
    let mut probs: BTreeMap<u64, f64> = BTreeMap::new();
    for b in &branches {
        for (state_idx, a) in b.sv.iter().enumerate() {
            let p = b.weight * a.norm_sq();
            if p == 0.0 {
                continue;
            }
            let mut classical = b.bits;
            for &(wire, clbit) in &reads {
                if (state_idx >> (n - 1 - wire)) & 1 != 0 {
                    classical |= bit(clbit);
                } else {
                    classical &= !bit(clbit);
                }
            }
            *probs.entry(classical).or_default() += p;
        }
    }
    Ok(probs.into_iter().collect())
}

/// Split every branch by the outcome of measuring `qubit`.
///
/// Each outcome with nonzero probability becomes a branch with its weight
/// multiplied by that probability and the state projected and renormalised.
/// `record` sets or clears that classical bit to the outcome; `reset` moves a
/// |1> outcome back to |0>.
fn split_branches(
    branches: Vec<Branch>,
    n: u32,
    qubit: u32,
    record: Option<u64>,
    reset: bool,
) -> Vec<Branch> {
    let bit = 1usize << (n - 1 - qubit);
    let mut out = Vec::with_capacity(branches.len() * 2);
    for b in branches {
        let p1: f64 =
            b.sv.iter().enumerate().filter(|(i, _)| i & bit != 0).map(|(_, a)| a.norm_sq()).sum();
        let total: f64 = b.sv.iter().map(|a| a.norm_sq()).sum();
        let p0 = (total - p1).max(0.0);
        for (outcome, p) in [(false, p0), (true, p1)] {
            if p <= 1e-15 {
                continue;
            }
            let scale = 1.0 / p.sqrt();
            let mut sv = vec![C64::ZERO; b.sv.len()];
            for (i, a) in b.sv.iter().enumerate() {
                if (i & bit != 0) == outcome {
                    let target = if reset { i & !bit } else { i };
                    sv[target] = a.scale(scale);
                }
            }
            let mut bits = b.bits;
            if let Some(mask) = record {
                if outcome { bits |= mask } else { bits &= !mask }
            }
            out.push(Branch { weight: b.weight * p, sv, bits });
        }
    }
    out
}

// =============================================================================
// Shot sampling
// =============================================================================

/// Sample `n_shots` bitstrings from the cumulative distribution `cdf`
/// (built once per circuit) using the given RNG: one draw per shot, the
/// last bitstring if a draw falls past it.
fn sample_bitstrings(cdf: &Cdf, n_shots: u32, rng: &mut ChaCha8Rng) -> BTreeMap<u64, u32> {
    let mut counts = vec![0u32; cdf.len()];
    for _ in 0..n_shots {
        let r: f64 = rng.r#gen::<f64>();
        counts[cdf.pick(r).unwrap_or(cdf.len() - 1)] += 1;
    }
    counts.iter().enumerate().filter(|&(_, &c)| c > 0).map(|(k, &c)| (k as u64, c)).collect()
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use cqam_core::native_ir::{ApplyGate1q, ApplyGate2q, Circuit, Op, PhysicalQubit};
    use cqam_core::native_ir::{NativeGate1, NativeGate2};
    use std::f64::consts::PI;

    #[test]
    fn sampling_draws_what_a_scan_per_shot_draws() {
        let probs: Vec<f64> = (0..64).map(|k| if k % 3 == 0 { 0.0 } else { 1.0 / 42.0 }).collect();
        let mut scanned = BTreeMap::new();
        let mut rng = ChaCha8Rng::seed_from_u64(8);
        for _ in 0..3000 {
            let r: f64 = rng.r#gen::<f64>();
            let k = cqam_core::sampling::pick(probs.iter().copied(), r).unwrap_or(63);
            *scanned.entry(k as u64).or_insert(0u32) += 1;
        }
        let mut rng = ChaCha8Rng::seed_from_u64(8);
        let cdf = Cdf::new(probs.iter().copied());
        assert_eq!(sample_bitstrings(&cdf, 3000, &mut rng), scanned);
    }

    fn make_circuit_x() -> Circuit {
        // X gate on qubit 0 of a 1-qubit circuit
        let mut c = Circuit::new(1);
        c.ops.push(Op::Gate1q(ApplyGate1q { qubit: PhysicalQubit(0), gate: NativeGate1::X }));
        c.depth = 1;
        c
    }

    fn make_circuit_bell() -> Circuit {
        // H on qubit 0, then CX(0, 1) -- Bell state on 2 qubits.
        // H = Rz(pi/2) Sx Rz(pi/2)
        let mut c = Circuit::new(2);
        c.ops.push(Op::Gate1q(ApplyGate1q {
            qubit: PhysicalQubit(0),
            gate: NativeGate1::Rz(PI / 2.0),
        }));
        c.ops.push(Op::Gate1q(ApplyGate1q { qubit: PhysicalQubit(0), gate: NativeGate1::Sx }));
        c.ops.push(Op::Gate1q(ApplyGate1q {
            qubit: PhysicalQubit(0),
            gate: NativeGate1::Rz(PI / 2.0),
        }));
        c.ops.push(Op::Gate2q(ApplyGate2q {
            qubit_a: PhysicalQubit(0),
            qubit_b: PhysicalQubit(1),
            gate: NativeGate2::Cx,
        }));
        c.depth = 2;
        c
    }

    fn h_ops(q: u32) -> Vec<Op> {
        // H = Rz(pi/2) Sx Rz(pi/2), up to global phase.
        [NativeGate1::Rz(PI / 2.0), NativeGate1::Sx, NativeGate1::Rz(PI / 2.0)]
            .into_iter()
            .map(|gate| Op::Gate1q(ApplyGate1q { qubit: PhysicalQubit(q), gate }))
            .collect()
    }

    fn measure_op(q: u32, clbit: u32) -> Op {
        Op::Measure(native_ir::Observe { qubit: PhysicalQubit(q), clbit })
    }

    fn reset_op(q: u32) -> Op {
        Op::Reset(native_ir::QubitReset { qubit: PhysicalQubit(q) })
    }

    fn circuit_of(n: u32, ops: Vec<Op>) -> Circuit {
        let mut c = Circuit::new(n);
        c.ops = ops;
        c
    }

    #[test]
    fn test_reset_after_x_gives_zero() {
        // The mock used to skip resets, so this measured 1.
        let c = circuit_of(
            1,
            vec![
                Op::Gate1q(ApplyGate1q { qubit: PhysicalQubit(0), gate: NativeGate1::X }),
                reset_op(0),
                measure_op(0, 0),
            ],
        );
        let probs = outcome_distribution(&c).unwrap();
        assert!((probs[0] - 1.0).abs() < 1e-12, "{probs:?}");
    }

    #[test]
    fn test_reset_of_an_entangled_qubit_leaves_its_partner_mixed() {
        // Bell pair, then reset qubit 0: c0 is always 0, c1 is 0 or 1 at 1/2.
        let mut ops = h_ops(0);
        ops.push(Op::Gate2q(ApplyGate2q {
            qubit_a: PhysicalQubit(0),
            qubit_b: PhysicalQubit(1),
            gate: NativeGate2::Cx,
        }));
        ops.extend([reset_op(0), measure_op(0, 0), measure_op(1, 1)]);
        let probs = outcome_distribution(&circuit_of(2, ops)).unwrap();
        // Outcome index: c0 is bit 0.
        assert!((probs[0b00] - 0.5).abs() < 1e-12, "{probs:?}");
        assert!((probs[0b10] - 0.5).abs() < 1e-12, "{probs:?}");
        assert!(probs[0b01].abs() < 1e-12 && probs[0b11].abs() < 1e-12, "{probs:?}");
    }

    /// Classical bit c is bit c of the outcome, whichever qubit it reads;
    /// without Measure ops, qubit q is bit q.
    #[test]
    fn test_classical_bit_c_is_outcome_bit_c() {
        let x = |q| Op::Gate1q(ApplyGate1q { qubit: PhysicalQubit(q), gate: NativeGate1::X });
        // Qubit 0 in |1> read into c2, qubit 2 (|0>) into c0, qubit 1 into c1.
        let ops = vec![x(0), measure_op(0, 2), measure_op(1, 1), measure_op(2, 0)];
        let probs = outcome_distribution(&circuit_of(3, ops)).unwrap();
        assert!((probs[0b100] - 1.0).abs() < 1e-12, "{probs:?}");
        let ops = vec![x(0), measure_op(0, 0), measure_op(2, 1)];
        let probs = outcome_distribution(&circuit_of(3, ops)).unwrap();
        assert!((probs[0b01] - 1.0).abs() < 1e-12, "{probs:?}");
        // No Measure ops: X on qubit 1 of 3 is outcome 0b010; on qubit 0, 0b001.
        for (q, outcome) in [(1, 0b010), (0, 0b001), (2, 0b100)] {
            let probs = outcome_distribution(&circuit_of(3, vec![x(q)])).unwrap();
            assert!((probs[outcome] - 1.0).abs() < 1e-12, "X on {q}: {probs:?}");
        }
    }

    #[test]
    fn test_mid_circuit_measurement_collapses_the_state() {
        // H, measure into c0, H, measure into c1. The first measurement
        // collapses the qubit, so all four outcomes have probability 1/4; the
        // mock used to skip it, and H H = I gave c0 = c1 = 0 every time.
        let mut ops = h_ops(0);
        ops.push(measure_op(0, 0));
        ops.extend(h_ops(0));
        ops.push(measure_op(0, 1));
        let probs = outcome_distribution(&circuit_of(1, ops)).unwrap();
        for (k, p) in probs.iter().enumerate() {
            assert!((p - 0.25).abs() < 1e-12, "outcome {k}: {p}");
        }
    }

    #[test]
    fn test_submit_samples_the_branched_distribution() {
        let mut backend = make_backend_seeded(3);
        let c = circuit_of(
            1,
            vec![
                Op::Gate1q(ApplyGate1q { qubit: PhysicalQubit(0), gate: NativeGate1::X }),
                reset_op(0),
                measure_op(0, 0),
            ],
        );
        let result = backend.submit(&c, &convergence(), 500).unwrap();
        assert_eq!(result.counts.get(&0).copied().unwrap_or(0), result.total_shots);
    }

    /// A circuit submitted again is drawn from the distribution kept the
    /// first time: the same counts as simulating it anew, from the same
    /// stream, and a clone (a worker's backend) shares the cache.
    #[test]
    fn test_a_repeated_circuit_is_simulated_once() {
        let mut cached = make_backend_seeded(5);
        let mut fresh = make_backend_seeded(5);
        fresh.set_cache_limits(CacheLimits::OFF);
        for _ in 0..3 {
            let a = cached.submit(&make_circuit_bell(), &convergence(), 1000).unwrap();
            let b = fresh.submit(&make_circuit_bell(), &convergence(), 1000).unwrap();
            assert_eq!(a.counts, b.counts);
        }
        let stats = |b: &MockQpuBackend| b.cache_stats().unwrap().1;
        assert_eq!((stats(&cached).hits, stats(&cached).misses), (2, 1));
        assert_eq!((stats(&fresh).hits, stats(&fresh).misses), (0, 3));
        let mut worker = cached.clone();
        worker.submit(&make_circuit_bell(), &convergence(), 1000).unwrap();
        assert_eq!(stats(&cached).hits, 3);
        // Another circuit misses.
        cached.submit(&make_circuit_x(), &convergence(), 1000).unwrap();
        assert_eq!(stats(&cached).misses, 2);
    }

    /// The metrics say how many jobs ran and whether the estimates
    /// converged, or the budget ended the run.
    #[test]
    fn test_metrics_say_whether_the_shots_converged() {
        let mut backend = make_backend_seeded(3);
        let x = backend.submit(&make_circuit_x(), &convergence(), 1000).unwrap();
        assert_eq!((x.metrics.batches, x.metrics.converged), (1, true));
        // A Bell pair needs about 2400 shots at the default +-0.02.
        let bell = backend.submit(&make_circuit_bell(), &convergence(), 200).unwrap();
        assert_eq!((bell.metrics.batches, bell.metrics.converged), (2, false));
    }

    /// A minimum batch of 0 made every batch empty: no shots were taken,
    /// the estimator never converged and submit never returned.
    #[test]
    fn test_a_zero_minimum_batch_is_refused() {
        let (answer, wait) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut backend = make_backend_seeded(1);
            let criterion = ConvergenceCriterion { min_batch_size: 0, ..convergence() };
            let result = backend.submit(&make_empty_circuit(), &criterion, 100);
            let _ = answer.send(result.map(|raw| raw.total_shots));
        });
        let result = wait.recv_timeout(std::time::Duration::from_secs(10)).expect("submit hung");
        let err = result.unwrap_err().to_string();
        assert!(err.contains("min_batch_size must be at least 1"), "{err}");
    }

    fn make_empty_circuit() -> Circuit {
        // No gates -- identity on 1 qubit
        Circuit::new(1)
    }

    fn convergence() -> ConvergenceCriterion {
        ConvergenceCriterion {
            confidence: 0.95,
            max_error: 0.02,
            min_batch_size: 100,
            ..ConvergenceCriterion::default()
        }
    }

    fn make_backend_seeded(seed: u64) -> MockQpuBackend {
        MockQpuBackend::with_config(
            ConnectivityGraph::all_to_all(27),
            NativeGateSet::Superconducting,
            27,
            MockCalibrationData::default(),
            Some(seed),
        )
    }

    #[test]
    fn test_x_gate_measures_one() {
        let mut backend = make_backend_seeded(42);
        let circuit = make_circuit_x();
        let conv = convergence();
        let result = backend.submit(&circuit, &conv, 1000).unwrap();
        // X gate on |0> produces |1>; expect bitstring 1 to dominate
        let count_1 = *result.counts.get(&1).unwrap_or(&0);
        let count_0 = *result.counts.get(&0).unwrap_or(&0);
        assert!(
            count_1 > count_0,
            "X gate should produce |1> state; got 0:{} 1:{}",
            count_0,
            count_1
        );
        // All shots should be on |1> (no |0> expected)
        assert_eq!(count_0, 0, "X gate on |0> must not produce any |0> outcomes");
        assert_eq!(
            count_1, result.total_shots,
            "X gate should produce 100% |1>; got {}/{}",
            count_1, result.total_shots
        );
    }

    #[test]
    fn test_bell_circuit_correlated() {
        let mut backend = make_backend_seeded(7);
        let circuit = make_circuit_bell();
        let conv = convergence();
        let result = backend.submit(&circuit, &conv, 2000).unwrap();
        // Bell state: only 00 (0) and 11 (3) should appear
        for (&bitstring, &count) in &result.counts {
            assert!(
                bitstring == 0 || bitstring == 3,
                "Bell state should only produce 00 or 11, got bitstring {} with {} shots",
                bitstring,
                count
            );
        }
        let count_00 = *result.counts.get(&0).unwrap_or(&0);
        let count_11 = *result.counts.get(&3).unwrap_or(&0);
        assert!(count_00 > 0 && count_11 > 0, "Both 00 and 11 must appear in Bell state");
    }

    #[test]
    fn test_shot_budget_respected() {
        let mut backend = make_backend_seeded(1);
        let circuit = make_circuit_x();
        let conv = convergence();
        let budget = 500;
        let result = backend.submit(&circuit, &conv, budget).unwrap();
        assert!(
            result.total_shots <= budget,
            "total_shots {} must not exceed budget {}",
            result.total_shots,
            budget
        );
    }

    #[test]
    fn test_connectivity_validation() {
        // Use a linear-2 topology: only qubits 0-1 connected
        let backend = MockQpuBackend::with_config(
            ConnectivityGraph::linear(3),
            NativeGateSet::Superconducting,
            3,
            MockCalibrationData::default(),
            Some(0),
        );
        // Circuit with CX(0, 2) -- qubits 0 and 2 are NOT connected on linear(3)
        let mut circuit = Circuit::new(3);
        circuit.ops.push(Op::Gate2q(ApplyGate2q {
            qubit_a: PhysicalQubit(0),
            qubit_b: PhysicalQubit(2),
            gate: NativeGate2::Cx,
        }));
        let err = backend.compile(&circuit);
        assert!(err.is_err(), "Should reject non-adjacent qubit pair on linear topology");
    }

    #[test]
    fn test_qubit_allocation_limit() {
        let backend = MockQpuBackend::with_config(
            ConnectivityGraph::all_to_all(5),
            NativeGateSet::Superconducting,
            5,
            MockCalibrationData::default(),
            Some(0),
        );
        // Circuit requiring 6 qubits but backend only has 5
        let circuit = Circuit::new(6);
        let err = backend.compile(&circuit);
        assert!(err.is_err(), "Should reject circuit exceeding max_qubits");
    }

    #[test]
    fn test_calibration_defaults_reasonable() {
        let data = MockCalibrationData::default();
        assert!(data.t1 > 0.0 && data.t1 < 1.0, "T1 should be in microsecond range");
        assert!(data.t2 > 0.0 && data.t2 < data.t1, "T2 should be positive and < T1");
        assert!(data.single_gate_error > 0.0 && data.single_gate_error < 0.1);
        assert!(data.two_gate_error > 0.0 && data.two_gate_error < 0.5);
        assert!(data.readout_error > 0.0 && data.readout_error < 0.5);
        assert!(data.single_gate_time > 0.0 && data.single_gate_time < 1e-6);
        assert!(data.two_gate_time > 0.0 && data.two_gate_time < 1e-5);
    }

    #[test]
    fn test_fidelity_decreases_with_depth() {
        let data = MockCalibrationData::default();
        let mut shallow = Circuit::new(2);
        shallow.ops.push(Op::Gate1q(ApplyGate1q { qubit: PhysicalQubit(0), gate: NativeGate1::X }));

        let mut deep = Circuit::new(2);
        for _ in 0..20 {
            deep.ops
                .push(Op::Gate1q(ApplyGate1q { qubit: PhysicalQubit(0), gate: NativeGate1::X }));
            deep.ops.push(Op::Gate2q(ApplyGate2q {
                qubit_a: PhysicalQubit(0),
                qubit_b: PhysicalQubit(1),
                gate: NativeGate2::Cx,
            }));
        }

        let f_shallow = data.estimate_circuit_fidelity(&shallow);
        let f_deep = data.estimate_circuit_fidelity(&deep);
        assert!(f_shallow > f_deep, "deeper circuit should have lower fidelity");
    }

    #[test]
    fn test_deterministic_with_seed() {
        let circuit = make_circuit_bell();
        let conv = convergence();

        let mut b1 = make_backend_seeded(12345);
        let r1 = b1.submit(&circuit, &conv, 500).unwrap();

        let mut b2 = make_backend_seeded(12345);
        let r2 = b2.submit(&circuit, &conv, 500).unwrap();

        assert_eq!(r1.counts, r2.counts, "same seed must produce identical results");
        assert_eq!(r1.total_shots, r2.total_shots);
    }

    #[test]
    fn test_identity_circuit_measures_zero() {
        let mut backend = make_backend_seeded(99);
        let circuit = make_empty_circuit();
        let conv = convergence();
        let result = backend.submit(&circuit, &conv, 1000).unwrap();
        // No gates applied: should measure |0> every time
        let count_0 = *result.counts.get(&0).unwrap_or(&0);
        assert_eq!(
            count_0, result.total_shots,
            "Identity circuit should produce 100% |0>; got {}/{}",
            count_0, result.total_shots
        );
        // Ensure no other outcomes appear
        assert_eq!(result.counts.len(), 1, "Only |0> should appear in counts");
    }

    #[test]
    fn test_mock_qpu_clone_independent_rng() {
        // Two clones from the same seeded backend must produce identical results
        // (each clone gets its own copy of the RNG state at clone time).
        let circuit = make_circuit_bell();
        let conv = convergence();

        let base = make_backend_seeded(99999);
        let mut c1 = base.clone();
        let mut c2 = base.clone();

        let r1 = c1.submit(&circuit, &conv, 500).unwrap();
        let r2 = c2.submit(&circuit, &conv, 500).unwrap();

        // Both clones start from identical RNG state, so results must match
        assert_eq!(r1.counts, r2.counts, "clones from same state must produce identical results");
        assert_eq!(r1.total_shots, r2.total_shots);
    }

    #[test]
    fn test_rz_sx_decomposition() {
        // Verify that Rz(pi/2) -> Sx -> Rz(pi/2) produces H-like behavior.
        // H|0> = |+> = (|0> + |1>) / sqrt(2), so P(0) = P(1) = 0.5.
        let mut backend = make_backend_seeded(55);
        let mut circuit = Circuit::new(1);
        circuit.ops.push(Op::Gate1q(ApplyGate1q {
            qubit: PhysicalQubit(0),
            gate: NativeGate1::Rz(PI / 2.0),
        }));
        circuit
            .ops
            .push(Op::Gate1q(ApplyGate1q { qubit: PhysicalQubit(0), gate: NativeGate1::Sx }));
        circuit.ops.push(Op::Gate1q(ApplyGate1q {
            qubit: PhysicalQubit(0),
            gate: NativeGate1::Rz(PI / 2.0),
        }));

        let conv = ConvergenceCriterion {
            confidence: 0.95,
            max_error: 0.02,
            min_batch_size: 200,
            ..ConvergenceCriterion::default()
        };
        let result = backend.submit(&circuit, &conv, 5000).unwrap();
        let total = result.total_shots as f64;
        let p0 = *result.counts.get(&0).unwrap_or(&0) as f64 / total;
        let p1 = *result.counts.get(&1).unwrap_or(&0) as f64 / total;
        assert!((p0 - 0.5).abs() < 0.10, "Rz-Sx-Rz should produce ~50% |0>; got {:.3}", p0);
        assert!((p1 - 0.5).abs() < 0.10, "Rz-Sx-Rz should produce ~50% |1>; got {:.3}", p1);
    }
}
