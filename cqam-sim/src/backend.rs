//! SimulationBackend: concrete QuantumBackend implementation using cqam-sim.
//!
//! Keeps quantum states in a [`StateEngine`] (by default the CPU engine,
//! [`CpuEngine`]), keyed by monotonically increasing `QRegHandle` IDs. The
//! backend decodes and lowers kernels, applies noise models, enforces size
//! limits and draws every random number; the engine holds the states and
//! does the arithmetic.

use cqam_core::sampling::pick;
use rand::SeedableRng;
use rand::{Rng, RngCore};
use rand_chacha::ChaCha8Rng;
use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Arc, Mutex, MutexGuard};

use cqam_core::circuit_ir::{Gate1q, Gate2q};
use cqam_core::error::CqamError;
use cqam_core::instruction::{DistId, KernelId, ObserveMode};
use cqam_core::kernel_spec::KernelSpec;
use cqam_core::lru::{CacheLimits, CacheStats, ExactKey, Lru, MIB};
use cqam_core::quantum_backend::{
    DIST_FLOOR, KernelParams, MeasResult, MonitorReadings, ObserveResult, QOpResult, QRegHandle,
    QuantumBackend, RegisterOp, check_basis_index, parity_qubits,
};
use cqam_engine::engine::{Capabilities, StateEngine};
use cqam_engine::prim::Prim;
use std::ops::Range;

use crate::complex::C64;
use crate::constants::DEFAULT_DENSITY_MATRIX_LIMIT;
use crate::engine::CpuEngine;
use crate::noise::profile::density_matrix_bytes;
use crate::noise::{NoiseMethod, NoiseModel, channel, channels};

/// Concrete QuantumBackend implementation using the cqam-sim simulation engine.
///
/// What the noise since a register's preparation has left on record, for
/// the decoherence monitors.
#[derive(Debug, Clone, Copy, PartialEq)]
struct NoiseRecord {
    /// The quantum jumps ([`is_jump`](cqam_engine::prim::is_jump)) sampled
    /// in its trajectory, under the trajectory noise method: the
    /// trajectory's record of errors, which its purity (1) does not show.
    jumps: u64,
    /// The estimated success probability: the product, over the noise
    /// channels it went through, of each one's chance of no jump on a
    /// random state ([`no_jump_probability`](cqam_engine::prim::no_jump_probability)),
    /// and of each mid-circuit readout's chance of being right. What
    /// calibration predicts, blind to the state.
    esp: f64,
    /// The qubits whose erasure the device heralded (bit q: qubit q), under
    /// the trajectory method ([`NoiseModel::erasure`]).
    erased: u64,
}

impl NoiseRecord {
    /// No noise.
    const CLEAN: NoiseRecord = NoiseRecord { jumps: 0, esp: 1.0, erased: 0 };

    /// The record of `channels` before any is sampled: no jumps, and the
    /// product of their chances of none.
    fn expected(channels: &[Prim]) -> NoiseRecord {
        let esp = channels
            .iter()
            .map(|c| match c {
                Prim::Channel { kraus, .. } => cqam_engine::prim::no_jump_probability(kraus),
                _ => 1.0,
            })
            .product();
        NoiseRecord { jumps: 0, esp, erased: 0 }
    }

    /// This record followed by `next`, on the same qubits.
    fn then(self, next: NoiseRecord) -> NoiseRecord {
        NoiseRecord {
            jumps: self.jumps + next.jumps,
            esp: self.esp * next.esp,
            erased: self.erased | next.erased,
        }
    }

    /// The record of the product of a register with this record and
    /// `first_qubits` qubits, then one with `next`: its qubits follow.
    fn tensor(self, first_qubits: u8, next: NoiseRecord) -> NoiseRecord {
        let shifted = next.erased.checked_shl(u32::from(first_qubits)).unwrap_or(0);
        self.then(next).with_erased(self.erased | shifted)
    }

    /// This record with `erased` the heralded qubits.
    fn with_erased(self, erased: u64) -> NoiseRecord {
        NoiseRecord { erased, ..self }
    }
}

/// The erasure channels `model` puts on `qubits` after a gate, if it has
/// erasures ([`NoiseModel::erasure`]).
fn erasure_channels(model: &dyn NoiseModel, qubits: &[u8]) -> Vec<Prim> {
    model.erasure().map_or_else(Vec::new, |erasure| {
        let kraus = channels::erasure(erasure.rate);
        qubits.iter().map(|&q| channel(&[q], kraus.clone())).collect()
    })
}

/// The single-qubit Paulis I, X, Y and Z: an erased qubit's trajectory
/// takes one at random.
const PAULIS: [[C64; 4]; 4] = [
    [C64::ONE, C64::ZERO, C64::ZERO, C64::ONE],
    [C64::ZERO, C64::ONE, C64::ONE, C64::ZERO],
    [C64::ZERO, C64(0.0, -1.0), C64(0.0, 1.0), C64::ZERO],
    [C64::ONE, C64::ZERO, C64::ZERO, C64(-1.0, 0.0)],
];

/// Stores quantum states in a HashMap keyed by monotonically increasing handle IDs.
/// Owns its own RNG for reproducible measurements.
pub struct SimulationBackend<E: StateEngine = CpuEngine> {
    /// Holds the states and applies operations to them.
    engine: E,
    /// The engine's capabilities, read once.
    capabilities: Capabilities,
    /// State storage: handle -> engine state.
    states: HashMap<u64, E::State>,
    /// Purity of mixed states, where known: computed once, then carried
    /// through operations that preserve it (noiseless unitaries).
    purities: HashMap<u64, f64>,
    /// What the noise since each state's preparation has left on record
    /// for the decoherence monitors. Absent: none.
    records: HashMap<u64, NoiseRecord>,
    /// Next handle ID to assign (monotonically increasing).
    next_id: u64,
    /// Seedable RNG for reproducible measurements.
    rng: ChaCha8Rng,
    /// Whether density matrix mode is forced (affects max_qubits).
    force_density_matrix: bool,
    /// Optional noise model. When Some, noise is injected after every
    /// gate, at prep, and at readout, and during idle periods if
    /// `idle_noise` is set.
    noise_model: Option<Arc<dyn NoiseModel>>,
    /// Active noise simulation method.
    noise_method: Option<NoiseMethod>,
    /// Whether the qubits a gate does not act on decay for its duration.
    idle_noise: bool,
    /// Largest density matrix (in bytes) this backend will create; `None`
    /// means no limit.
    density_matrix_limit: Option<u64>,
    /// Seconds of device time spent: gates and mid-circuit readouts, one
    /// after another, under a noise model (whose times they take), and
    /// waits. See [`QuantumBackend::clock`].
    clock: f64,
    /// The states in quantum memory, with the clock when each was stored
    /// ([`QuantumBackend::store_in_memory`]).
    stored: HashMap<u64, f64>,
    /// The model the predicted monitor's estimates come from, when it is
    /// not the noise model: a calibration that has drifted from the device.
    calibration: Option<Arc<dyn NoiseModel>>,
    /// The `qcustom` matrices found unitary, by their exact entries,
    /// shared with copies (shot replays' and `hfork` workers' backends):
    /// the check is O(dim^3), against the O(dim^2) of comparing a matrix.
    unitary_checks: Arc<Mutex<Lru<ExactKey, ()>>>,
}

/// How many `qcustom` matrices found unitary the backend keeps, and in how
/// many bytes: a matrix past the byte limit (12 qubits and more) is
/// checked every time.
pub const UNITARY_CHECK_CACHE: CacheLimits = CacheLimits::new(16, 64 * MIB);

impl SimulationBackend {
    /// Create a new SimulationBackend on the CPU engine, with default
    /// settings.
    pub fn new() -> Self {
        Self::with_engine(CpuEngine)
    }
}

impl<E: StateEngine> SimulationBackend<E> {
    /// Create a SimulationBackend whose states live in `engine`.
    pub fn with_engine(engine: E) -> Self {
        Self {
            capabilities: engine.capabilities(),
            engine,
            states: HashMap::new(),
            purities: HashMap::new(),
            records: HashMap::new(),
            next_id: 0,
            rng: ChaCha8Rng::from_entropy(),
            force_density_matrix: false,
            noise_model: None,
            noise_method: None,
            idle_noise: false,
            density_matrix_limit: Some(DEFAULT_DENSITY_MATRIX_LIMIT),
            clock: 0.0,
            stored: HashMap::new(),
            calibration: None,
            unitary_checks: Arc::new(Mutex::new(Lru::new(UNITARY_CHECK_CACHE))),
        }
    }

    /// Bound the cache of `qcustom` matrices found unitary by `limits`
    /// from now on ([`CacheLimits::OFF`]: check every matrix every time).
    /// Copies of the backend share the cache, and the limits.
    pub fn set_cache_limits(&mut self, limits: CacheLimits) {
        self.unitary_checks().set_limits(limits);
    }

    /// What the cache of `qcustom` matrices found unitary did: a hit is a
    /// check skipped.
    pub fn cache_stats(&self) -> CacheStats {
        self.unitary_checks().stats()
    }

    /// The cache of matrices found unitary. A panic elsewhere leaves it
    /// consistent: every change to it is a single call.
    fn unitary_checks(&self) -> MutexGuard<'_, Lru<ExactKey, ()>> {
        self.unitary_checks.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The engine holding the states.
    pub fn engine(&self) -> &E {
        &self.engine
    }

    /// Take the predicted monitor's estimates from `model` instead of the
    /// noise model: the noise still comes from the noise model, so a model
    /// that differs is a calibration that has drifted from the device
    /// (`--calibration`). `None`: the noise model's own.
    pub fn set_calibration(&mut self, model: Option<Arc<dyn NoiseModel>>) {
        self.calibration = model;
    }

    /// The chance of no error the predicted monitor estimates for the
    /// noise a model's `channels_of` gives: from the calibration model if
    /// one is set, else `actual`, the noise model's own.
    fn predicted_esp(
        &self,
        actual: f64,
        channels_of: impl Fn(&dyn NoiseModel) -> Vec<Prim>,
    ) -> f64 {
        match &self.calibration {
            Some(model) => NoiseRecord::expected(&channels_of(model.as_ref())).esp,
            None => actual,
        }
    }

    /// Apply idle decoherence: while a gate acts, every other qubit of its
    /// register decays for the gate's duration ([`NoiseModel::kraus_idle`]).
    ///
    /// This schedules gates one after another, as the VM executes them, so it
    /// over-counts decay for gates hardware would run in parallel. Default:
    /// off, so only the qubits a gate acts on decay.
    pub fn set_idle_noise(&mut self, enabled: bool) {
        self.idle_noise = enabled;
    }

    /// Whether idle noise is applied.
    pub fn idle_noise(&self) -> bool {
        self.idle_noise
    }

    /// Refuse to create a density matrix larger than `limit` bytes; `None`
    /// removes the limit. Default: [`DEFAULT_DENSITY_MATRIX_LIMIT`].
    pub fn set_density_matrix_limit(&mut self, limit: Option<u64>) {
        self.density_matrix_limit = limit;
    }

    /// The density-matrix size limit in bytes, if any.
    pub fn density_matrix_limit(&self) -> Option<u64> {
        self.density_matrix_limit
    }

    /// Whether noise will turn statevectors into density matrices.
    fn noise_needs_density_matrices(&self) -> bool {
        self.noise_model.is_some() && self.noise_method == Some(NoiseMethod::DensityMatrix)
    }

    /// Fail before allocating a density matrix over the limit: one that big
    /// would exhaust memory instead of raising an error.
    fn check_density_matrix_size(&self, instruction: &str, qubits: u8) -> Result<(), CqamError> {
        let bytes = density_matrix_bytes(qubits);
        match self.density_matrix_limit {
            Some(limit) if bytes > limit => Err(CqamError::DensityMatrixTooLarge {
                instruction: instruction.to_string(),
                qubits,
                bytes,
                limit,
            }),
            _ => Ok(()),
        }
    }

    /// Set whether density matrix mode is forced.
    pub fn set_force_density_matrix(&mut self, force: bool) {
        self.force_density_matrix = force;
    }

    /// Whether density matrix mode is forced.
    pub fn force_density_matrix(&self) -> bool {
        self.force_density_matrix
    }

    /// Set the noise model and method. When noise_model is Some and
    /// method is DensityMatrix, automatically forces density matrix mode.
    pub fn set_noise_model(&mut self, model: Option<Arc<dyn NoiseModel>>, method: NoiseMethod) {
        if model.is_some() && method == NoiseMethod::DensityMatrix {
            self.force_density_matrix = true;
        }
        self.noise_model = model;
        self.noise_method = Some(method);
    }

    /// Whether a noise model is active.
    pub fn has_noise_model(&self) -> bool {
        self.noise_model.is_some()
    }

    /// Apply noise `channels` by the configured method: exactly on a density
    /// matrix (the density-matrix method first makes the state one), or one
    /// sampled branch of each, in order, on a statevector under the
    /// trajectory method. Returns what it leaves on record: the quantum
    /// jumps sampled, and the channels' chance of no error.
    fn apply_noise(
        &mut self,
        state: &mut E::State,
        channels: &[Prim],
    ) -> Result<NoiseRecord, CqamError> {
        let expected = NoiseRecord::expected(channels);
        match self.noise_method {
            Some(NoiseMethod::DensityMatrix) => {
                self.engine.promote(state)?;
                self.engine.apply(state, channels)?;
                Ok(expected)
            }
            // A mixed register has no trajectory to sample: apply the
            // channels exactly (the trajectories' average).
            Some(NoiseMethod::Trajectory) if self.engine.is_mixed(state) => {
                self.engine.apply(state, channels)?;
                Ok(expected)
            }
            Some(NoiseMethod::Trajectory) => {
                let mut jumps = 0;
                for c in channels {
                    let r = self.rng.r#gen();
                    jumps += self.engine.sample_channel(state, c, r)? as u64;
                }
                Ok(NoiseRecord { jumps, ..expected })
            }
            None => Ok(NoiseRecord::CLEAN),
        }
    }

    /// Apply post-gate noise to a register for a single-qubit gate,
    /// returning what it leaves on record.
    fn inject_single_gate_noise(
        &mut self,
        state: &mut E::State,
        target_qubit: u8,
    ) -> Result<NoiseRecord, CqamError> {
        let Some(noise) = self.noise_model.clone() else { return Ok(NoiseRecord::CLEAN) };
        let gate_time = noise.single_gate_time();
        self.clock += gate_time;
        let mut gate =
            self.apply_noise(state, &noise.single_gate_channels(target_qubit, gate_time))?;
        gate.esp = self.predicted_esp(gate.esp, |m| {
            m.single_gate_channels(target_qubit, m.single_gate_time())
        });
        let gate = gate.then(self.inject_erasures(state, &[target_qubit])?);
        Ok(gate.then(self.inject_idle_noise(state, &[target_qubit], gate_time)?))
    }

    /// Apply post-gate noise to a register for a two-qubit gate, returning
    /// what it leaves on record.
    fn inject_two_qubit_gate_noise(
        &mut self,
        state: &mut E::State,
        qubit_a: u8,
        qubit_b: u8,
    ) -> Result<NoiseRecord, CqamError> {
        let Some(noise) = self.noise_model.clone() else { return Ok(NoiseRecord::CLEAN) };
        let gate_time = noise.two_gate_time();
        self.clock += gate_time;
        let channels = noise.two_qubit_gate_channels(qubit_a, qubit_b, gate_time);
        let mut gate = self.apply_noise(state, &channels)?;
        gate.esp = self.predicted_esp(gate.esp, |m| {
            m.two_qubit_gate_channels(qubit_a, qubit_b, m.two_gate_time())
        });
        let gate = gate.then(self.inject_erasures(state, &[qubit_a, qubit_b])?);
        Ok(gate.then(self.inject_idle_noise(state, &[qubit_a, qubit_b], gate_time)?))
    }

    /// Leakage after a gate on `qubits`, as erasures, if the model has them
    /// ([`NoiseModel::erasure`]): exactly on a density matrix (the erasure
    /// channel, whose herald no one reads); sampled on a statevector under
    /// the trajectory method, where an erased qubit takes a random Pauli (a
    /// jump on record) and the device heralds it with the model's
    /// efficiency. Returns what it leaves on record.
    fn inject_erasures(
        &mut self,
        state: &mut E::State,
        qubits: &[u8],
    ) -> Result<NoiseRecord, CqamError> {
        let predicted =
            |b: &Self, actual: f64| b.predicted_esp(actual, |m| erasure_channels(m, qubits));
        let Some(erasure) = self.noise_model.as_ref().and_then(|noise| noise.erasure()) else {
            return Ok(NoiseRecord { esp: predicted(self, 1.0), ..NoiseRecord::CLEAN });
        };
        let channels = erasure_channels(self.noise_model.as_deref().expect("a model"), qubits);
        if self.noise_method != Some(NoiseMethod::Trajectory) || self.engine.is_mixed(state) {
            let mut record = self.apply_noise(state, &channels)?;
            record.esp = predicted(self, record.esp);
            return Ok(record);
        }
        let mut record = NoiseRecord::expected(&channels);
        record.esp = predicted(self, record.esp);
        for &q in qubits {
            if self.rng.r#gen::<f64>() >= erasure.rate {
                continue;
            }
            let pauli = PAULIS[self.rng.gen_range(0..4)];
            self.engine.apply(
                state,
                &[Prim::Mat { targets: vec![q], controls: vec![], m: pauli.to_vec() }],
            )?;
            record.jumps += 1;
            if self.rng.r#gen::<f64>() < erasure.herald_efficiency {
                record.erased |= 1 << q;
            }
        }
        Ok(record)
    }

    /// Apply idle decoherence to the qubits of `state` not in `busy`, if
    /// idle noise is enabled: exactly on a density matrix, sampled on a
    /// statevector under the trajectory method. Returns what it leaves on
    /// record.
    fn inject_idle_noise(
        &mut self,
        state: &mut E::State,
        busy: &[u8],
        duration: f64,
    ) -> Result<NoiseRecord, CqamError> {
        if !self.idle_noise {
            return Ok(NoiseRecord::CLEAN);
        }
        let Some(noise) = self.noise_model.clone() else { return Ok(NoiseRecord::CLEAN) };
        let n = self.engine.num_qubits(state);
        let idle: Vec<u8> = (0..n).filter(|q| !busy.contains(q)).collect();
        let channels = noise.idle_channels(&idle, duration);
        let mut record = match (self.noise_method, self.engine.is_mixed(state)) {
            (Some(_), true) => {
                self.engine.apply(state, &channels)?;
                NoiseRecord::expected(&channels)
            }
            (Some(NoiseMethod::Trajectory), false) => self.apply_noise(state, &channels)?,
            // Density-matrix method: the gate noise already promoted it.
            (Some(NoiseMethod::DensityMatrix), false) | (None, _) => {
                return Ok(NoiseRecord::CLEAN);
            }
        };
        record.esp = self.predicted_esp(record.esp, |m| m.idle_channels(&idle, duration));
        Ok(record)
    }

    /// Allocate a new handle and store the given state.
    fn alloc(&mut self, state: E::State) -> QRegHandle {
        let id = self.next_id;
        self.next_id += 1;
        self.states.insert(id, state);
        QRegHandle(id)
    }

    /// The error for a handle with no state.
    fn unknown_handle(handle: QRegHandle) -> CqamError {
        CqamError::UnknownHandle { handle: handle.0 }
    }

    /// Get a reference to the state for a handle.
    fn get_state(&self, handle: QRegHandle) -> Result<&E::State, CqamError> {
        self.states.get(&handle.0).ok_or_else(|| Self::unknown_handle(handle))
    }

    /// Apply `op` to `state` in place, followed by the noise the model
    /// attaches to it, and return the purity after it given `purity` before
    /// it (if either is known), and what its noise leaves on record. If
    /// the operation itself fails, `state` is unchanged; if its noise
    /// fails, the operation has been applied.
    ///
    /// Every kernel and gate is unitary except INIT, whose result is pure;
    /// only noise changes the purity.
    fn apply_op_to(
        &mut self,
        state: &mut E::State,
        op: &RegisterOp<'_>,
        purity: Option<f64>,
    ) -> Result<(Option<f64>, NoiseRecord), CqamError> {
        let noiseless = self.noise_model.is_none();
        let mut record = NoiseRecord::CLEAN;
        let after = match op {
            RegisterOp::Kernel { kernel: KernelId::Init, .. } if noiseless => Some(1.0),
            _ if noiseless => purity,
            _ => None,
        };
        let n = self.engine.num_qubits(state);
        let mat = |targets: Vec<u8>, m: Vec<C64>| Prim::Mat { targets, controls: vec![], m };
        match op {
            RegisterOp::Kernel { kernel, params } => {
                // Kernels run in place as engine primitives, in the state's
                // own representation; INIT replaces the state.
                match KernelSpec::decode(*kernel, params, n)? {
                    KernelSpec::Init => {
                        let mixed = self.engine.is_mixed(state);
                        *state = self.engine.prepare(DistId::Uniform, n, mixed)?;
                    }
                    spec => self.engine.apply(state, &cqam_engine::lower::lower(&spec, n)?)?,
                }
                // Kernels carry no noise channel of their own, but under the
                // density-matrix method the register becomes one.
                if self.noise_needs_density_matrices() {
                    self.engine.promote(state)?;
                }
            }
            RegisterOp::SingleGate { qubit, gate } => {
                let m = gate.try_matrix()?.to_vec();
                self.engine.apply(state, &[mat(vec![*qubit], m)])?;
                record = self.inject_single_gate_noise(state, *qubit)?;
            }
            RegisterOp::TwoQubitGate { qubit_a, qubit_b, gate } => {
                let m = gate.matrix().to_vec();
                self.engine.apply(state, &[mat(vec![*qubit_a, *qubit_b], m)])?;
                record = self.inject_two_qubit_gate_noise(state, *qubit_a, *qubit_b)?;
            }
            RegisterOp::CustomUnitary { unitary, dim } => {
                self.check_custom_unitary_once(1 << n, unitary, *dim)?;
                self.engine.apply(state, &[mat((0..n).collect(), unitary.to_vec())])?;
            }
            // The simulator feeds outcomes back: the VM never conditions a
            // gate inside the circuit here.
            RegisterOp::Conditioned { .. } => {
                return Err(CqamError::QpuUnsupportedOperation {
                    operation: "conditioned gate".to_string(),
                    detail: "the simulator feeds outcomes back instead".to_string(),
                });
            }
        }
        Ok((after, record))
    }

    /// [`Self::check_custom_unitary`], unless the same matrix, on a space
    /// of the same dimension, passed it before.
    fn check_custom_unitary_once(
        &self,
        qr_dim: usize,
        unitary: &[C64],
        dim: usize,
    ) -> Result<(), CqamError> {
        let key = ExactKey::of(|e| {
            qr_dim.hash(e);
            dim.hash(e);
            unitary.len().hash(e);
            for c in unitary {
                c.0.to_bits().hash(e);
                c.1.to_bits().hash(e);
            }
        });
        if self.unitary_checks().get(&key).is_some() {
            return Ok(());
        }
        Self::check_custom_unitary(qr_dim, unitary, dim)?;
        let size = key.size();
        self.unitary_checks().insert(key, (), size);
        Ok(())
    }

    /// Fail unless `unitary` is a `dim` x `dim` unitary on a space of
    /// dimension `qr_dim`.
    fn check_custom_unitary(qr_dim: usize, unitary: &[C64], dim: usize) -> Result<(), CqamError> {
        if dim != qr_dim || unitary.len() != dim * dim {
            return Err(CqamError::TypeMismatch {
                instruction: "QCUSTOM".to_string(),
                detail: format!(
                    "dim={} ({} entries) but Q[src] dimension={}",
                    dim,
                    unitary.len(),
                    qr_dim
                ),
            });
        }

        // Validate unitarity: U^dagger * U ~= I
        let tol = 1e-6;
        for i in 0..dim {
            for j in 0..dim {
                let mut re_sum = 0.0_f64;
                let mut im_sum = 0.0_f64;
                for k in 0..dim {
                    let a = unitary[k * dim + i];
                    let b = unitary[k * dim + j];
                    re_sum += a.0 * b.0 + a.1 * b.1;
                    im_sum += a.0 * b.1 - a.1 * b.0;
                }
                let expected_re = if i == j { 1.0 } else { 0.0 };
                if (re_sum - expected_re).abs() > tol || im_sum.abs() > tol {
                    return Err(CqamError::TypeMismatch {
                        instruction: "QCUSTOM".to_string(),
                        detail: format!(
                            "matrix is not unitary: (U^dagger*U)[{}][{}] = ({:.6}, {:.6}), expected ({:.1}, 0.0)",
                            i, j, re_sum, im_sum, expected_re
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    /// The metadata of the state under `handle`. A mixed state's purity,
    /// an O(dim^2) reduction, is computed only if it is not already known.
    fn op_result(&mut self, handle: QRegHandle) -> QOpResult {
        let state = &self.states[&handle.0];
        let engine = &self.engine;
        let purity = if engine.is_mixed(state) {
            *self.purities.entry(handle.0).or_insert_with(|| engine.purity(state))
        } else {
            1.0
        };
        let record = self.record_of(handle);
        // The jump record exists only for sampled trajectories.
        let trajectory = self.noise_method == Some(NoiseMethod::Trajectory);
        QOpResult {
            purity,
            num_qubits: engine.num_qubits(state),
            jumps: trajectory.then_some(record.jumps),
            esp: Some(record.esp),
        }
    }

    /// The noise record of the state under `handle`.
    fn record_of(&self, handle: QRegHandle) -> NoiseRecord {
        self.records.get(&handle.0).copied().unwrap_or(NoiseRecord::CLEAN)
    }

    /// Set the noise record of `handle`.
    fn set_record(&mut self, handle: QRegHandle, record: NoiseRecord) {
        if record == NoiseRecord::CLEAN {
            self.records.remove(&handle.0);
        } else {
            self.records.insert(handle.0, record);
        }
    }

    /// The purity of the state under `handle`, if known without computing it.
    fn known_purity(&self, handle: QRegHandle) -> Option<f64> {
        let state = self.states.get(&handle.0)?;
        if self.engine.is_mixed(state) { self.purities.get(&handle.0).copied() } else { Some(1.0) }
    }

    /// Store a state whose purity is `known` (if it is) and whose
    /// noise since its preparation left `record`, returning its handle and
    /// metadata.
    fn alloc_result(
        &mut self,
        state: E::State,
        known: Option<f64>,
        record: NoiseRecord,
    ) -> (QRegHandle, QOpResult) {
        let handle = self.alloc(state);
        if let Some(purity) = known {
            self.purities.insert(handle.0, purity);
        }
        self.set_record(handle, record);
        (handle, self.op_result(handle))
    }

    /// The engine, and the state under `handle` to change in place. The
    /// state's recorded purity is forgotten.
    fn engine_and_state(&mut self, handle: QRegHandle) -> Result<(&E, &mut E::State), CqamError> {
        self.purities.remove(&handle.0);
        let state = self.states.get_mut(&handle.0).ok_or_else(|| Self::unknown_handle(handle))?;
        Ok((&self.engine, state))
    }

    /// Remove the state under `handle`, with its purity and noise record.
    fn take_state(&mut self, handle: QRegHandle) -> Result<E::State, CqamError> {
        self.purities.remove(&handle.0);
        self.records.remove(&handle.0);
        self.states.remove(&handle.0).ok_or_else(|| Self::unknown_handle(handle))
    }

    /// The number of qubits and dimension of the state under `handle`.
    fn shape(&self, handle: QRegHandle) -> Result<(u8, usize), CqamError> {
        let n = self.engine.num_qubits(self.get_state(handle)?);
        Ok((n, 1usize << n))
    }

    /// Fail unless `qubit` is a qubit of the state under `handle`.
    fn check_qubit(
        &self,
        handle: QRegHandle,
        qubit: u8,
        instruction: &str,
    ) -> Result<(), CqamError> {
        let (n, _) = self.shape(handle)?;
        if qubit < n {
            Ok(())
        } else {
            Err(CqamError::QuantumIndexOutOfRange {
                instruction: instruction.to_string(),
                index: qubit as usize,
                limit: n as usize,
            })
        }
    }

    /// The noise model, if it has readout error.
    fn readout_noise(&self) -> Option<&Arc<dyn NoiseModel>> {
        self.noise_model.as_ref().filter(|noise| noise.has_readout_noise())
    }

    /// The bit a measurement of `qubit` reports when it collapsed to
    /// `outcome`: the outcome itself, or with readout error a draw from the
    /// model's confusion of it (one more uniform number). The readout takes
    /// the model's `readout_time` on the clock.
    fn read_out(&mut self, outcome: u8, qubit: u8) -> u8 {
        if let Some(noise) = &self.noise_model {
            self.clock += noise.readout_time();
        }
        let Some(noise) = self.readout_noise().cloned() else { return outcome };
        let mut probs = [f64::from(1 - outcome), f64::from(outcome)];
        noise.readout_noise(&mut probs, qubit);
        if self.rng.r#gen::<f64>() < probs[0] { 0 } else { 1 }
    }

    /// The chance that a readout of `qubit` reports the value it collapsed
    /// to, averaged over the two: 1 - (P(1|0) + P(0|1)) / 2.
    fn readout_success(&self, qubit: u8) -> f64 {
        let Some(actual) = self.readout_noise() else { return 1.0 };
        // The predicted monitor's estimate: the calibration's, if set.
        let noise = self.calibration.as_ref().unwrap_or(actual);
        let (mut from0, mut from1) = ([1.0, 0.0], [0.0, 1.0]);
        noise.readout_noise(&mut from0, qubit);
        noise.readout_noise(&mut from1, qubit);
        1.0 - (from0[1] + from1[0]) / 2.0
    }

    /// The probabilities of the outcomes of reading out every qubit of
    /// `state`: its basis-state probabilities, through the readout error.
    fn observed_probabilities(&self, state: &E::State) -> Result<Vec<f64>, CqamError> {
        let dim = 1usize << self.engine.num_qubits(state);
        let mut probs = self.engine.probabilities(state, 0..dim)?;
        if let Some(noise) = self.readout_noise() {
            noise.readout_noise(&mut probs, 0);
        }
        Ok(probs)
    }

    /// Internal observe implementation (shared between observe and sample).
    fn observe_impl(
        &self,
        state: &E::State,
        mode: ObserveMode,
        ctx0: usize,
        _ctx1: usize,
        rng: &mut ChaCha8Rng,
    ) -> Result<ObserveResult, CqamError> {
        let dim = 1usize << self.engine.num_qubits(state);
        match mode {
            ObserveMode::Dist => {
                let probs = self.observed_probabilities(state)?;
                let dist_pairs: Vec<(u64, f64)> = probs
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| **p >= DIST_FLOOR)
                    .map(|(k, p)| (k as u64, *p))
                    .collect();
                Ok(ObserveResult::Dist(dist_pairs))
            }
            ObserveMode::Prob => {
                if ctx0 >= dim {
                    return Err(CqamError::QuantumIndexOutOfRange {
                        instruction: "QOBSERVE/PROB".to_string(),
                        index: ctx0,
                        limit: dim,
                    });
                }
                // Readout error mixes the outcomes: it needs them all.
                let p = if self.readout_noise().is_some() {
                    self.observed_probabilities(state)?[ctx0]
                } else {
                    self.engine.probabilities(state, ctx0..ctx0 + 1)?[0]
                };
                Ok(ObserveResult::Prob(p))
            }
            ObserveMode::Sample => {
                let r: f64 = rng.gen_range(0.0..1.0);
                // Readout error mixes the outcomes: it needs them all.
                if self.readout_noise().is_none() {
                    return Ok(ObserveResult::Sample(self.engine.sample(state, r)? as i64));
                }
                let probs = self.observed_probabilities(state)?;
                let outcome = pick(probs.iter().copied(), r).unwrap_or(probs.len() - 1);
                Ok(ObserveResult::Sample(outcome as i64))
            }
        }
    }
}

impl Default for SimulationBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl<E: StateEngine> SimulationBackend<E> {
    /// This backend with none of its states: the same engine, settings and
    /// random stream.
    fn without_states(&self) -> Self {
        Self {
            engine: self.engine.clone(),
            capabilities: self.capabilities.clone(),
            states: HashMap::new(),
            purities: HashMap::new(),
            records: HashMap::new(),
            next_id: self.next_id,
            rng: self.rng.clone(),
            force_density_matrix: self.force_density_matrix,
            noise_model: self.noise_model.clone(),
            noise_method: self.noise_method,
            idle_noise: self.idle_noise,
            density_matrix_limit: self.density_matrix_limit,
            clock: self.clock,
            stored: HashMap::new(),
            calibration: self.calibration.clone(),
            unitary_checks: Arc::clone(&self.unitary_checks),
        }
    }
}

impl<E: StateEngine> Clone for SimulationBackend<E> {
    fn clone(&self) -> Self {
        let mut copy = self.without_states();
        copy.states = self
            .states
            .iter()
            .map(|(&id, state)| {
                (id, self.engine.duplicate(state).expect("the engine could not copy a state"))
            })
            .collect();
        copy.purities = self.purities.clone();
        copy.records = self.records.clone();
        copy.stored = self.stored.clone();
        copy
    }
}

impl<E: StateEngine> QuantumBackend for SimulationBackend<E> {
    fn prep(
        &mut self,
        dist: DistId,
        num_qubits: u8,
        force_mixed: bool,
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        if force_mixed || self.force_density_matrix {
            self.check_density_matrix_size("QPREP", num_qubits)?;
        }
        let mut state = self.engine.prepare(dist, num_qubits, force_mixed)?;
        // Prep noise: exact channels on a density matrix, or one sampled
        // trajectory of them on a statevector.
        let mut record = NoiseRecord::CLEAN;
        if let Some(noise) = self.noise_model.clone() {
            let n = self.engine.num_qubits(&state);
            let channels = noise.prep_channels(n);
            record = self.apply_noise(&mut state, &channels)?;
            record.esp = self.predicted_esp(record.esp, |m| m.prep_channels(n));
        }
        Ok(self.alloc_result(state, None, record))
    }

    fn prep_from_amplitudes(
        &mut self,
        amplitudes: &[C64],
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        if self.noise_needs_density_matrices() {
            self.check_density_matrix_size("QENCODE", amplitudes.len().trailing_zeros() as u8)?;
        }
        let state = self.engine.prepare_amplitudes(amplitudes.to_vec())?;
        Ok(self.alloc_result(state, None, NoiseRecord::CLEAN))
    }

    fn prep_mixed(
        &mut self,
        ensemble: &[(f64, &[C64])],
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        if let Some((_, state)) = ensemble.first() {
            self.check_density_matrix_size("QMIXED", state.len().trailing_zeros() as u8)?;
        }
        let state = self.engine.prepare_mixture(ensemble)?;
        Ok(self.alloc_result(state, None, NoiseRecord::CLEAN))
    }

    fn apply_kernel(
        &mut self,
        handle: QRegHandle,
        kernel: KernelId,
        params: &KernelParams,
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        self.apply(handle, &RegisterOp::Kernel { kernel, params })
    }

    fn apply_single_gate(
        &mut self,
        handle: QRegHandle,
        target_qubit: u8,
        gate: &[C64; 4],
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        let gate = Gate1q::Custom(Box::new(*gate));
        self.apply(handle, &RegisterOp::SingleGate { qubit: target_qubit, gate })
    }

    fn apply_two_qubit_gate(
        &mut self,
        handle: QRegHandle,
        qubit_a: u8,
        qubit_b: u8,
        gate: &[C64; 16],
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        let gate = Gate2q::Custom(Box::new(*gate));
        self.apply(handle, &RegisterOp::TwoQubitGate { qubit_a, qubit_b, gate })
    }

    fn apply_custom_unitary(
        &mut self,
        handle: QRegHandle,
        unitary: &[C64],
        dim: usize,
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        self.apply(handle, &RegisterOp::CustomUnitary { unitary, dim })
    }

    fn apply(
        &mut self,
        handle: QRegHandle,
        op: &RegisterOp<'_>,
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        let mut state = self.engine.duplicate(self.get_state(handle)?)?;
        let (purity, noise) = self.apply_op_to(&mut state, op, self.known_purity(handle))?;
        Ok(self.alloc_result(state, purity, self.record_of(handle).then(noise)))
    }

    fn apply_in_place(
        &mut self,
        handle: QRegHandle,
        ops: &[RegisterOp<'_>],
    ) -> Result<QOpResult, CqamError> {
        let mut purity = self.known_purity(handle);
        let mut record = self.record_of(handle);
        let mut state = self.take_state(handle)?;
        let outcome = ops.iter().try_for_each(|op| {
            let (after, noise) = self.apply_op_to(&mut state, op, purity)?;
            purity = after;
            record = record.then(noise);
            Ok(())
        });
        self.states.insert(handle.0, state);
        self.set_record(handle, record);
        if let Some(purity) = purity.filter(|_| outcome.is_ok()) {
            self.purities.insert(handle.0, purity);
        }
        outcome.map(|()| self.op_result(handle))
    }

    fn observe(
        &mut self,
        handle: QRegHandle,
        mode: ObserveMode,
        ctx0: usize,
        ctx1: usize,
    ) -> Result<ObserveResult, CqamError> {
        let state = self.take_state(handle)?;
        // A distribution stays on the device, unless readout error must mix
        // its outcomes here.
        if mode == ObserveMode::Dist
            && self.readout_noise().is_none()
            && self.engine.keeps_distributions()
        {
            return Ok(ObserveResult::DeviceDist(self.engine.keep_distribution(state)?));
        }
        let mut rng = self.rng.clone();
        let result = self.observe_impl(&state, mode, ctx0, ctx1, &mut rng);
        // Advance the real RNG if Sample mode was used (to keep determinism)
        if matches!(mode, ObserveMode::Sample) {
            self.rng = rng;
        }
        result
    }

    fn measure_qubit(
        &mut self,
        handle: QRegHandle,
        target_qubit: u8,
    ) -> Result<(QRegHandle, MeasResult), CqamError> {
        self.check_qubit(handle, target_qubit, "QMEAS")?;
        let r = self.rng.r#gen();
        let (engine, state) = self.engine_and_state(handle)?;
        let collapsed = engine.measure(state, target_qubit, r)?;
        let outcome = self.read_out(collapsed, target_qubit);
        // A wrong readout is an error the outcome carries forward.
        let readout = NoiseRecord { esp: self.readout_success(target_qubit), ..NoiseRecord::CLEAN };
        let record = self.record_of(handle).then(readout);
        let state = self.take_state(handle)?;
        let (new_handle, result) = self.alloc_result(state, None, record);
        let (purity, jumps, esp) = (result.purity, result.jumps, result.esp);
        Ok((new_handle, MeasResult { outcome, purity, jumps, esp }))
    }

    /// The ideal parity measurement: the projector itself. The engine
    /// gathers the parity onto the highest selected qubit with CNOTs that
    /// carry no noise, measures it and undoes the gathering, which is the
    /// projector exactly; only the readout errs, as a native parity
    /// readout would. (A device without one pays for the CNOTs: the
    /// trait's default.)
    fn measure_parity(
        &mut self,
        handle: QRegHandle,
        mask: u64,
    ) -> Result<(QRegHandle, MeasResult), CqamError> {
        let (n, _) = self.shape(handle)?;
        let qubits = parity_qubits(mask, n, "QMEASP")?;
        let (&target, others) = qubits.split_last().expect("parity_qubits selects some qubit");
        let ladder: Vec<Prim> = others
            .iter()
            .map(|&c| Prim::Perm { targets: vec![target], controls: vec![c], table: vec![1, 0] })
            .collect();
        let r = self.rng.r#gen();
        let (engine, state) = self.engine_and_state(handle)?;
        engine.apply(state, &ladder)?;
        let collapsed = engine.measure(state, target, r)?;
        engine.apply(state, &ladder)?;
        let outcome = self.read_out(collapsed, target);
        let readout = NoiseRecord { esp: self.readout_success(target), ..NoiseRecord::CLEAN };
        let record = self.record_of(handle).then(readout);
        let state = self.take_state(handle)?;
        let (new_handle, result) = self.alloc_result(state, None, record);
        let (purity, jumps, esp) = (result.purity, result.jumps, result.esp);
        Ok((new_handle, MeasResult { outcome, purity, jumps, esp }))
    }

    fn tensor_product(
        &mut self,
        handle_a: QRegHandle,
        handle_b: QRegHandle,
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        // Pre-check both handles exist
        let a = self.get_state(handle_a)?;
        let b = self.get_state(handle_b)?;
        let mixed = self.engine.is_mixed(a)
            || self.engine.is_mixed(b)
            || self.noise_needs_density_matrices();
        if mixed {
            let qubits = self.engine.num_qubits(a).saturating_add(self.engine.num_qubits(b));
            self.check_density_matrix_size("QTENSOR", qubits)?;
        }

        // Both handles are consumed, but only once the product exists: on
        // error the operands stay. (The same handle twice is rho (x) rho.)
        let result = self.engine.tensor(a, b)?;
        // Tr((a (x) b)^2) = Tr(a^2) Tr(b^2): each factor's purity is known,
        // or found on its 4^n entries instead of the product's 4^(n_a + n_b).
        let purity = self.purity(handle_a)? * self.purity(handle_b)?;
        let first_qubits = self.engine.num_qubits(self.get_state(handle_a)?);
        let record = self.record_of(handle_a).tensor(first_qubits, self.record_of(handle_b));
        self.take_state(handle_a)?;
        if handle_b != handle_a {
            self.take_state(handle_b)?;
        }
        Ok(self.alloc_result(result, Some(purity), record))
    }

    fn partial_trace(
        &mut self,
        handle: QRegHandle,
        num_qubits_a: u8,
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        let (n, _) = self.shape(handle)?;
        if num_qubits_a < n {
            // The reduced state is a density matrix: fail before allocating it.
            self.check_density_matrix_size("QPTRACE", num_qubits_a)?;
        }
        let result = self.engine.partial_trace(self.get_state(handle)?, num_qubits_a)?;
        // The heralds of the qubits kept.
        let kept = 1u64.checked_shl(u32::from(num_qubits_a)).map_or(u64::MAX, |m| m - 1);
        let record = self.record_of(handle);
        Ok(self.alloc_result(result, None, record.with_erased(record.erased & kept)))
    }

    fn reset_qubit(
        &mut self,
        handle: QRegHandle,
        target_qubit: u8,
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        self.check_qubit(handle, target_qubit, "QRESET")?;
        let r = self.rng.r#gen();
        let (engine, state) = self.engine_and_state(handle)?;
        if engine.measure(state, target_qubit, r)? == 1 {
            // Pauli-X to flip back to |0>
            let x = vec![C64::ZERO, C64::ONE, C64::ONE, C64::ZERO];
            let flip = Prim::Mat { targets: vec![target_qubit], controls: vec![], m: x };
            engine.apply(state, &[flip])?;
        }
        // A reset qubit is in the qubit space again: its herald is spent.
        let record = self.record_of(handle);
        let record = record.with_erased(record.erased & !(1u64 << target_qubit));
        let state = self.take_state(handle)?;
        Ok(self.alloc_result(state, None, record))
    }

    fn prep_product_state(
        &mut self,
        handle: QRegHandle,
        amplitudes: &[(C64, C64)],
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        let (n, _) = self.shape(handle)?;
        if amplitudes.len() > n as usize {
            return Err(CqamError::QuantumIndexOutOfRange {
                instruction: "prep_product_state".to_string(),
                index: amplitudes.len(),
                limit: n as usize,
            });
        }
        let mut record = self.record_of(handle);
        let mut state = self.take_state(handle)?;

        // One U3(theta, phi, 0) = [[cos(t/2), -sin(t/2)],
        //                           [e^{i*p}*sin(t/2), e^{i*p}*cos(t/2)]]
        // per qubit. U3|0> = (cos(t/2), e^{i*p} sin(t/2)) is alpha|0> +
        // beta|1> up to the global phase arg(alpha): theta sets the
        // magnitudes, phi = arg(beta) - arg(alpha) the relative phase, as
        // cqam-micro decomposes it for a QPU.
        for (i, &(alpha, beta)) in amplitudes.iter().enumerate() {
            let alpha_abs = (alpha.0 * alpha.0 + alpha.1 * alpha.1).sqrt();
            let eps = 1e-12;

            let (theta, phi) = if alpha_abs < eps {
                (std::f64::consts::PI, beta.1.atan2(beta.0))
            } else {
                let theta = 2.0 * alpha_abs.clamp(0.0, 1.0).acos();
                (theta, beta.1.atan2(beta.0) - alpha.1.atan2(alpha.0))
            };

            let ct = (theta / 2.0).cos();
            let st = (theta / 2.0).sin();
            let (cos_p, sin_p) = (phi.cos(), phi.sin());

            let gate = vec![
                C64(ct, 0.0),
                C64(-st, 0.0),
                C64(cos_p * st, sin_p * st),
                C64(cos_p * ct, sin_p * ct),
            ];

            let q = i as u8;
            let u3 = Prim::Mat { targets: vec![q], controls: vec![], m: gate };
            self.engine.apply(&mut state, &[u3])?;
            record = record.then(self.inject_single_gate_noise(&mut state, q)?);
        }

        Ok(self.alloc_result(state, None, record))
    }

    fn apply_teleportation_noise(&mut self, handle: QRegHandle) -> Result<(), CqamError> {
        let fidelity = match self.noise_model {
            Some(ref noise) => noise.bell_pair_fidelity(),
            None => return Ok(()),
        };
        if fidelity >= 1.0 {
            return Ok(());
        }
        let p = 1.0 - fidelity; // depolarizing parameter
        let kraus = channels::depolarizing_single(p);
        let record = self.record_of(handle);
        let mut state = self.take_state(handle)?;
        let n = self.engine.num_qubits(&state);
        let channels: Vec<Prim> = (0..n).map(|q| channel(&[q], kraus.clone())).collect();
        let outcome = self.apply_noise(&mut state, &channels).map(|mut r| {
            r.esp = self.predicted_esp(r.esp, |m| {
                let kraus = channels::depolarizing_single((1.0 - m.bell_pair_fidelity()).max(0.0));
                (0..n).map(|q| channel(&[q], kraus.clone())).collect()
            });
            r
        });
        self.states.insert(handle.0, state);
        self.set_record(handle, record.then(*outcome.as_ref().unwrap_or(&NoiseRecord::CLEAN)));
        outcome.map(|_| ())
    }

    /// The heralds on the state's record. Under the density-matrix method
    /// a model that heralds erasures is an error: the method averages
    /// erasures over shots, so no herald is seen.
    fn heralded_erasures(&self, handle: QRegHandle) -> Result<u64, CqamError> {
        self.get_state(handle)?;
        let heralds = self
            .noise_model
            .as_ref()
            .and_then(|noise| noise.erasure())
            .is_some_and(|e| e.rate > 0.0 && e.herald_efficiency > 0.0);
        if heralds && self.noise_method != Some(NoiseMethod::Trajectory) {
            return Err(CqamError::ConfigError(
                "erasure heralds: the density-matrix method averages erasures over shots, so \
                 no herald is seen; use the trajectory method (--noise-method trajectory)"
                    .to_string(),
            ));
        }
        Ok(self.record_of(handle).erased)
    }

    /// Attempts until one succeeds, each with the model's
    /// [`NoiseModel::bell_pair_success`]: a geometric draw.
    fn share_bell_pair(&mut self) -> Result<u32, CqamError> {
        let p = self.noise_model.as_ref().map_or(1.0, |noise| noise.bell_pair_success());
        if p >= 1.0 {
            return Ok(1);
        }
        if p.is_nan() || p <= 0.0 {
            return Err(CqamError::ConfigError(format!(
                "the Bell pair success probability is {p}: no teleportation can succeed"
            )));
        }
        let mut attempts = 1u32;
        while self.rng.r#gen::<f64>() >= p {
            attempts = attempts.saturating_add(1);
        }
        Ok(attempts)
    }

    fn store_in_memory(&mut self, handle: QRegHandle) -> Result<(), CqamError> {
        self.get_state(handle)?;
        self.stored.insert(handle.0, self.clock);
        Ok(())
    }

    /// The state decays with the model's memory channel
    /// ([`NoiseModel::kraus_memory`]) on every qubit for the device time
    /// since it was stored: exactly on a density matrix, sampled on a
    /// trajectory.
    fn load_from_memory(&mut self, handle: QRegHandle) -> Result<(), CqamError> {
        let Some(since) = self.stored.remove(&handle.0) else { return Ok(()) };
        let Some(noise) = self.noise_model.clone() else { return Ok(()) };
        let duration = self.clock - since;
        if duration <= 0.0 {
            return Ok(());
        }
        let record = self.record_of(handle);
        let mut state = self.take_state(handle)?;
        let kraus = noise.kraus_memory(duration);
        let n = self.engine.num_qubits(&state);
        let channels: Vec<Prim> = (0..n).map(|q| channel(&[q], kraus.clone())).collect();
        let outcome = self.apply_noise(&mut state, &channels).map(|mut r| {
            r.esp = self.predicted_esp(r.esp, |m| {
                let kraus = m.kraus_memory(duration);
                (0..n).map(|q| channel(&[q], kraus.clone())).collect()
            });
            r
        });
        self.states.insert(handle.0, state);
        self.set_record(handle, record.then(*outcome.as_ref().unwrap_or(&NoiseRecord::CLEAN)));
        outcome.map(|_| ())
    }

    fn clone_state(&mut self, handle: QRegHandle) -> Result<QRegHandle, CqamError> {
        let state = self.engine.duplicate(self.get_state(handle)?)?;
        let copy = self.alloc(state);
        self.set_record(copy, self.record_of(handle));
        Ok(copy)
    }

    fn replace_state(&mut self, dst: QRegHandle, src: QRegHandle) -> Result<(), CqamError> {
        if !self.states.contains_key(&dst.0) {
            return Err(Self::unknown_handle(dst));
        }
        let purity = self.known_purity(src);
        let record = self.record_of(src);
        let state = self.take_state(src)?;
        self.take_state(dst)?;
        self.states.insert(dst.0, state);
        self.set_record(dst, record);
        if let Some(purity) = purity {
            self.purities.insert(dst.0, purity);
        }
        Ok(())
    }

    fn release(&mut self, handle: QRegHandle) {
        let _ = self.take_state(handle);
        self.stored.remove(&handle.0);
    }

    fn num_qubits(&self, handle: QRegHandle) -> Result<u8, CqamError> {
        Ok(self.shape(handle)?.0)
    }

    fn dimension(&self, handle: QRegHandle) -> Result<usize, CqamError> {
        Ok(self.shape(handle)?.1)
    }

    fn capabilities(&self) -> Capabilities {
        self.capabilities.clone()
    }

    fn flush(&mut self) -> Result<(), CqamError> {
        self.engine.flush()
    }

    fn max_qubits(&self) -> u8 {
        if self.force_density_matrix {
            self.capabilities.max_mixed_qubits
        } else {
            self.capabilities.max_pure_qubits
        }
    }

    fn fork_rng(&mut self, thread_id: u16) {
        // Derive a fresh key from the current state, on a stream no thread
        // uses, then put each thread on its own stream under that key. Every
        // HFORK derives a new key, so later regions do not repeat earlier ones.
        let mut derive = self.rng.clone();
        derive.set_stream(u64::MAX);
        let mut key = [0u8; 32];
        derive.fill_bytes(&mut key);
        self.rng = ChaCha8Rng::from_seed(key);
        self.rng.set_stream(thread_id as u64);
    }

    fn fork_thread(&self, thread_id: u16) -> Self {
        let mut copy = self.without_states();
        copy.fork_rng(thread_id);
        copy
    }

    fn set_rng_seed(&mut self, seed: u64) {
        self.rng = ChaCha8Rng::seed_from_u64(seed);
    }

    fn purity(&self, handle: QRegHandle) -> Result<f64, CqamError> {
        let state = self.get_state(handle)?;
        Ok(self.known_purity(handle).unwrap_or_else(|| self.engine.purity(state)))
    }

    fn clock(&self) -> f64 {
        self.clock
    }

    fn monitor_readings(&self, handle: QRegHandle) -> Result<MonitorReadings, CqamError> {
        let purity = self.purity(handle)?;
        let record = self.record_of(handle);
        let trajectory = self.noise_method == Some(NoiseMethod::Trajectory);
        Ok(MonitorReadings {
            purity,
            jumps: trajectory.then_some(record.jumps),
            esp: Some(record.esp),
        })
    }

    fn feedforward_latency(&self) -> f64 {
        self.noise_model.as_ref().map_or(0.0, |noise| noise.feedforward_latency())
    }

    /// Every qubit of every live register decays with the model's idle
    /// channel for `duration`, whether or not idle noise is on: exactly on
    /// a density matrix, sampled on a trajectory (its jumps go on record).
    /// A state in quantum memory decays as the memory does instead, when
    /// it is loaded ([`QuantumBackend::load_from_memory`]).
    fn wait(&mut self, duration: f64) -> Result<f64, CqamError> {
        self.clock += duration;
        let Some(noise) = self.noise_model.clone() else { return Ok(1.0) };
        // In handle order, so a seeded run draws the same numbers.
        let mut ids: Vec<u64> =
            self.states.keys().copied().filter(|id| !self.stored.contains_key(id)).collect();
        ids.sort_unstable();
        let mut success = 1.0;
        for id in ids {
            let mut state = self.states.remove(&id).expect("a listed handle");
            let all: Vec<u8> = (0..self.engine.num_qubits(&state)).collect();
            let decayed = self.apply_noise(&mut state, &noise.idle_channels(&all, duration));
            self.states.insert(id, state);
            let mut record = decayed?;
            record.esp = self.predicted_esp(record.esp, |m| m.idle_channels(&all, duration));
            self.purities.remove(&id);
            success *= record.esp;
            let handle = QRegHandle(id);
            self.set_record(handle, self.record_of(handle).then(record));
        }
        Ok(success)
    }

    fn esp(&self, handle: QRegHandle) -> Option<f64> {
        self.states.contains_key(&handle.0).then(|| self.record_of(handle).esp)
    }

    fn is_pure(&self, handle: QRegHandle) -> Result<bool, CqamError> {
        Ok(!self.engine.is_mixed(self.get_state(handle)?))
    }

    fn diagonal_probabilities(&self, handle: QRegHandle) -> Result<Vec<f64>, CqamError> {
        let (_, dim) = self.shape(handle)?;
        self.engine.probabilities(self.get_state(handle)?, 0..dim)
    }

    fn get_element(&self, handle: QRegHandle, row: usize, col: usize) -> Result<C64, CqamError> {
        let (_, dim) = self.shape(handle)?;
        check_basis_index(col, dim)?;
        Ok(self.engine.row(self.get_state(handle)?, row, col..col + 1)?[0])
    }

    fn amplitude(&self, handle: QRegHandle, index: usize) -> Result<C64, CqamError> {
        let (_, dim) = self.shape(handle)?;
        check_basis_index(index, dim)?;
        Ok(self.engine.amplitudes(self.get_state(handle)?, index..index + 1)?[0])
    }

    fn probabilities_in(
        &self,
        handle: QRegHandle,
        range: Range<usize>,
    ) -> Result<Vec<f64>, CqamError> {
        self.engine.probabilities(self.get_state(handle)?, range)
    }

    fn amplitudes_in(
        &self,
        handle: QRegHandle,
        range: Range<usize>,
    ) -> Result<Vec<C64>, CqamError> {
        self.engine.amplitudes(self.get_state(handle)?, range)
    }

    fn row_elements(
        &self,
        handle: QRegHandle,
        row: usize,
        cols: Range<usize>,
    ) -> Result<Vec<C64>, CqamError> {
        self.engine.row(self.get_state(handle)?, row, cols)
    }
}
