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
use std::sync::Arc;

use cqam_core::circuit_ir::{Gate1q, Gate2q};
use cqam_core::error::CqamError;
use cqam_core::instruction::{DistId, KernelId, ObserveMode};
use cqam_core::kernel_spec::KernelSpec;
use cqam_core::quantum_backend::{
    DIST_FLOOR, KernelParams, MeasResult, ObserveResult, QOpResult, QRegHandle, QuantumBackend,
    RegisterOp, check_basis_index,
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
    /// The quantum jumps ([`is_jump`](cqam_engine::prim::is_jump)) sampled
    /// in each state's trajectory since it was prepared, under the
    /// trajectory noise method: the trajectory's record of errors, which
    /// its purity (1) does not show. Absent: none.
    jumps: HashMap<u64, u64>,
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
}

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
            jumps: HashMap::new(),
            next_id: 0,
            rng: ChaCha8Rng::from_entropy(),
            force_density_matrix: false,
            noise_model: None,
            noise_method: None,
            idle_noise: false,
            density_matrix_limit: Some(DEFAULT_DENSITY_MATRIX_LIMIT),
        }
    }

    /// The engine holding the states.
    pub fn engine(&self) -> &E {
        &self.engine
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
    /// trajectory method. Returns the number of quantum jumps sampled.
    fn apply_noise(&mut self, state: &mut E::State, channels: &[Prim]) -> Result<u64, CqamError> {
        match self.noise_method {
            Some(NoiseMethod::DensityMatrix) => {
                self.engine.promote(state)?;
                self.engine.apply(state, channels).map(|()| 0)
            }
            // A mixed register has no trajectory to sample: apply the
            // channels exactly (the trajectories' average).
            Some(NoiseMethod::Trajectory) if self.engine.is_mixed(state) => {
                self.engine.apply(state, channels).map(|()| 0)
            }
            Some(NoiseMethod::Trajectory) => {
                let mut jumps = 0;
                for c in channels {
                    let r = self.rng.r#gen();
                    jumps += self.engine.sample_channel(state, c, r)? as u64;
                }
                Ok(jumps)
            }
            None => Ok(0),
        }
    }

    /// Apply post-gate noise to a register for a single-qubit gate,
    /// returning the quantum jumps sampled.
    fn inject_single_gate_noise(
        &mut self,
        state: &mut E::State,
        target_qubit: u8,
    ) -> Result<u64, CqamError> {
        let Some(noise) = self.noise_model.clone() else { return Ok(0) };
        let gate_time = noise.single_gate_time();
        let jumps =
            self.apply_noise(state, &noise.single_gate_channels(target_qubit, gate_time))?;
        Ok(jumps + self.inject_idle_noise(state, &[target_qubit], gate_time)?)
    }

    /// Apply post-gate noise to a register for a two-qubit gate, returning
    /// the quantum jumps sampled.
    fn inject_two_qubit_gate_noise(
        &mut self,
        state: &mut E::State,
        qubit_a: u8,
        qubit_b: u8,
    ) -> Result<u64, CqamError> {
        let Some(noise) = self.noise_model.clone() else { return Ok(0) };
        let gate_time = noise.two_gate_time();
        let channels = noise.two_qubit_gate_channels(qubit_a, qubit_b, gate_time);
        let jumps = self.apply_noise(state, &channels)?;
        Ok(jumps + self.inject_idle_noise(state, &[qubit_a, qubit_b], gate_time)?)
    }

    /// Apply idle decoherence to the qubits of `state` not in `busy`, if
    /// idle noise is enabled: exactly on a density matrix, sampled on a
    /// statevector under the trajectory method. Returns the quantum jumps
    /// sampled.
    fn inject_idle_noise(
        &mut self,
        state: &mut E::State,
        busy: &[u8],
        duration: f64,
    ) -> Result<u64, CqamError> {
        if !self.idle_noise {
            return Ok(0);
        }
        let Some(noise) = self.noise_model.clone() else { return Ok(0) };
        let n = self.engine.num_qubits(state);
        let idle: Vec<u8> = (0..n).filter(|q| !busy.contains(q)).collect();
        let channels = noise.idle_channels(&idle, duration);
        match (self.noise_method, self.engine.is_mixed(state)) {
            (Some(_), true) => self.engine.apply(state, &channels).map(|()| 0),
            (Some(NoiseMethod::Trajectory), false) => self.apply_noise(state, &channels),
            // Density-matrix method: the gate noise already promoted it.
            (Some(NoiseMethod::DensityMatrix), false) | (None, _) => Ok(0),
        }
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
    /// it (if either is known), and the quantum jumps its noise sampled. If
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
    ) -> Result<(Option<f64>, u64), CqamError> {
        let noiseless = self.noise_model.is_none();
        let mut jumps = 0;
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
                jumps = self.inject_single_gate_noise(state, *qubit)?;
            }
            RegisterOp::TwoQubitGate { qubit_a, qubit_b, gate } => {
                let m = gate.matrix().to_vec();
                self.engine.apply(state, &[mat(vec![*qubit_a, *qubit_b], m)])?;
                jumps = self.inject_two_qubit_gate_noise(state, *qubit_a, *qubit_b)?;
            }
            RegisterOp::CustomUnitary { unitary, dim } => {
                Self::check_custom_unitary(1 << n, unitary, *dim)?;
                self.engine.apply(state, &[mat((0..n).collect(), unitary.to_vec())])?;
            }
        }
        Ok((after, jumps))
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
        QOpResult { purity, num_qubits: engine.num_qubits(state), jumps: self.jump_record(handle) }
    }

    /// The jumps in the trajectory of the state under `handle` since it was
    /// prepared, if it is a sampled trajectory (the trajectory noise
    /// method); `None` otherwise.
    fn jump_record(&self, handle: QRegHandle) -> Option<u64> {
        (self.noise_method == Some(NoiseMethod::Trajectory)).then(|| self.jumps_of(handle))
    }

    /// The jumps recorded for `handle` (0 if none).
    fn jumps_of(&self, handle: QRegHandle) -> u64 {
        self.jumps.get(&handle.0).copied().unwrap_or(0)
    }

    /// Record `count` jumps for `handle`.
    fn set_jumps(&mut self, handle: QRegHandle, count: u64) {
        if count > 0 {
            self.jumps.insert(handle.0, count);
        } else {
            self.jumps.remove(&handle.0);
        }
    }

    /// The purity of the state under `handle`, if known without computing it.
    fn known_purity(&self, handle: QRegHandle) -> Option<f64> {
        let state = self.states.get(&handle.0)?;
        if self.engine.is_mixed(state) { self.purities.get(&handle.0).copied() } else { Some(1.0) }
    }

    /// Store a state whose purity is `known` (if it is) and whose
    /// trajectory has had `jumps` since its preparation, returning its
    /// handle and metadata.
    fn alloc_result(
        &mut self,
        state: E::State,
        known: Option<f64>,
        jumps: u64,
    ) -> (QRegHandle, QOpResult) {
        let handle = self.alloc(state);
        if let Some(purity) = known {
            self.purities.insert(handle.0, purity);
        }
        self.set_jumps(handle, jumps);
        (handle, self.op_result(handle))
    }

    /// The engine, and the state under `handle` to change in place. The
    /// state's recorded purity is forgotten.
    fn engine_and_state(&mut self, handle: QRegHandle) -> Result<(&E, &mut E::State), CqamError> {
        self.purities.remove(&handle.0);
        let state = self.states.get_mut(&handle.0).ok_or_else(|| Self::unknown_handle(handle))?;
        Ok((&self.engine, state))
    }

    /// Remove the state under `handle`, with its purity and jump record.
    fn take_state(&mut self, handle: QRegHandle) -> Result<E::State, CqamError> {
        self.purities.remove(&handle.0);
        self.jumps.remove(&handle.0);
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
    /// model's confusion of it (one more uniform number).
    fn read_out(&mut self, outcome: u8, qubit: u8) -> u8 {
        let Some(noise) = self.readout_noise().cloned() else { return outcome };
        let mut probs = [f64::from(1 - outcome), f64::from(outcome)];
        noise.readout_noise(&mut probs, qubit);
        if self.rng.r#gen::<f64>() < probs[0] { 0 } else { 1 }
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
            jumps: HashMap::new(),
            next_id: self.next_id,
            rng: self.rng.clone(),
            force_density_matrix: self.force_density_matrix,
            noise_model: self.noise_model.clone(),
            noise_method: self.noise_method,
            idle_noise: self.idle_noise,
            density_matrix_limit: self.density_matrix_limit,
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
        copy.jumps = self.jumps.clone();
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
        let mut jumps = 0;
        if let Some(noise) = self.noise_model.clone() {
            let channels = noise.prep_channels(self.engine.num_qubits(&state));
            jumps = self.apply_noise(&mut state, &channels)?;
        }
        Ok(self.alloc_result(state, None, jumps))
    }

    fn prep_from_amplitudes(
        &mut self,
        amplitudes: &[C64],
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        if self.noise_needs_density_matrices() {
            self.check_density_matrix_size("QENCODE", amplitudes.len().trailing_zeros() as u8)?;
        }
        let state = self.engine.prepare_amplitudes(amplitudes.to_vec())?;
        Ok(self.alloc_result(state, None, 0))
    }

    fn prep_mixed(
        &mut self,
        ensemble: &[(f64, &[C64])],
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        if let Some((_, state)) = ensemble.first() {
            self.check_density_matrix_size("QMIXED", state.len().trailing_zeros() as u8)?;
        }
        let state = self.engine.prepare_mixture(ensemble)?;
        Ok(self.alloc_result(state, None, 0))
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
        let (purity, jumps) = self.apply_op_to(&mut state, op, self.known_purity(handle))?;
        Ok(self.alloc_result(state, purity, self.jumps_of(handle) + jumps))
    }

    fn apply_in_place(
        &mut self,
        handle: QRegHandle,
        ops: &[RegisterOp<'_>],
    ) -> Result<QOpResult, CqamError> {
        let mut purity = self.known_purity(handle);
        let mut jumps = self.jumps_of(handle);
        let mut state = self.take_state(handle)?;
        let outcome = ops.iter().try_for_each(|op| {
            let (after, sampled) = self.apply_op_to(&mut state, op, purity)?;
            purity = after;
            jumps += sampled;
            Ok(())
        });
        self.states.insert(handle.0, state);
        self.set_jumps(handle, jumps);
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
        let jumps = self.jumps_of(handle);
        let state = self.take_state(handle)?;
        let (new_handle, result) = self.alloc_result(state, None, jumps);
        Ok((new_handle, MeasResult { outcome, purity: result.purity, jumps: result.jumps }))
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
        let jumps = self.jumps_of(handle_a) + self.jumps_of(handle_b);
        self.take_state(handle_a)?;
        if handle_b != handle_a {
            self.take_state(handle_b)?;
        }
        Ok(self.alloc_result(result, Some(purity), jumps))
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
        Ok(self.alloc_result(result, None, self.jumps_of(handle)))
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
        let jumps = self.jumps_of(handle);
        let state = self.take_state(handle)?;
        Ok(self.alloc_result(state, None, jumps))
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
        let mut jumps = self.jumps_of(handle);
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
            jumps += self.inject_single_gate_noise(&mut state, q)?;
        }

        Ok(self.alloc_result(state, None, jumps))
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
        let jumps = self.jumps_of(handle);
        let mut state = self.take_state(handle)?;
        let n = self.engine.num_qubits(&state);
        let channels: Vec<Prim> = (0..n).map(|q| channel(&[q], kraus.clone())).collect();
        let outcome = self.apply_noise(&mut state, &channels);
        self.states.insert(handle.0, state);
        self.set_jumps(handle, jumps + *outcome.as_ref().unwrap_or(&0));
        outcome.map(|_| ())
    }

    fn clone_state(&mut self, handle: QRegHandle) -> Result<QRegHandle, CqamError> {
        let state = self.engine.duplicate(self.get_state(handle)?)?;
        let copy = self.alloc(state);
        self.set_jumps(copy, self.jumps_of(handle));
        Ok(copy)
    }

    fn replace_state(&mut self, dst: QRegHandle, src: QRegHandle) -> Result<(), CqamError> {
        if !self.states.contains_key(&dst.0) {
            return Err(Self::unknown_handle(dst));
        }
        let purity = self.known_purity(src);
        let jumps = self.jumps_of(src);
        let state = self.take_state(src)?;
        self.take_state(dst)?;
        self.states.insert(dst.0, state);
        self.set_jumps(dst, jumps);
        if let Some(purity) = purity {
            self.purities.insert(dst.0, purity);
        }
        Ok(())
    }

    fn release(&mut self, handle: QRegHandle) {
        let _ = self.take_state(handle);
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
