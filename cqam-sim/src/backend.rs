//! SimulationBackend: concrete QuantumBackend implementation using cqam-sim.
//!
//! Stores quantum states internally as `QuantumRegister` values, keyed by
//! monotonically increasing `QRegHandle` IDs. All quantum operations are
//! delegated to the existing kernel infrastructure in `cqam-sim`.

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
    KernelParams, MeasResult, ObserveResult, QOpResult, QRegHandle, QuantumBackend, RegisterOp,
    check_basis_index, check_basis_range,
};
use std::ops::Range;

use crate::complex::C64;
use crate::constants::DEFAULT_DENSITY_MATRIX_LIMIT;
use crate::constants::{MAX_QUBITS, MAX_SV_QUBITS};
use crate::density_matrix::DensityMatrix;
use crate::kernel::Kernel;
use crate::noise::profile::density_matrix_bytes;
use crate::noise::{NoiseMethod, NoiseModel, channels};
use crate::quantum_register::QuantumRegister;

/// Concrete QuantumBackend implementation using the cqam-sim simulation engine.
///
/// Stores quantum states in a HashMap keyed by monotonically increasing handle IDs.
/// Owns its own RNG for reproducible measurements.
pub struct SimulationBackend {
    /// State storage: handle -> QuantumRegister.
    states: HashMap<u64, QuantumRegister>,
    /// Purity of mixed states, where known: computed once, then carried
    /// through operations that preserve it (noiseless unitaries).
    purities: HashMap<u64, f64>,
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
    /// Create a new SimulationBackend with default settings.
    pub fn new() -> Self {
        Self {
            states: HashMap::new(),
            purities: HashMap::new(),
            next_id: 0,
            rng: ChaCha8Rng::from_entropy(),
            force_density_matrix: false,
            noise_model: None,
            noise_method: None,
            idle_noise: false,
            density_matrix_limit: Some(DEFAULT_DENSITY_MATRIX_LIMIT),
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

    /// Ensure a QuantumRegister is in Mixed form.
    fn ensure_density_matrix(qr: &mut QuantumRegister) {
        if let QuantumRegister::Pure(_) = qr {
            qr.ensure_mixed().expect("noise model requires density matrix but promotion failed");
        }
    }

    /// Extract &mut DensityMatrix from a QuantumRegister that has been promoted.
    fn as_density_matrix_mut(qr: &mut QuantumRegister) -> &mut DensityMatrix {
        match qr {
            QuantumRegister::Mixed(dm) => dm,
            QuantumRegister::Pure(_) => {
                panic!("expected Mixed variant after ensure_density_matrix")
            }
        }
    }

    /// Apply post-gate noise to a quantum register for a single-qubit gate.
    fn inject_single_gate_noise(&mut self, qr: &mut QuantumRegister, target_qubit: u8) {
        if let Some(ref noise) = self.noise_model {
            let gate_time = noise.single_gate_time();
            match self.noise_method {
                Some(NoiseMethod::DensityMatrix) => {
                    Self::ensure_density_matrix(qr);
                    let dm = Self::as_density_matrix_mut(qr);
                    noise.post_single_gate(dm, target_qubit, gate_time);
                }
                Some(NoiseMethod::Trajectory) => match qr {
                    QuantumRegister::Pure(sv) => {
                        let n = sv.num_qubits();
                        noise.trajectory_single_gate(
                            sv.amplitudes_mut(),
                            n,
                            target_qubit,
                            gate_time,
                            &mut self.rng,
                        );
                    }
                    // A mixed register has no trajectory to sample: apply
                    // the same channels exactly (the trajectories' average).
                    QuantumRegister::Mixed(dm) => {
                        for channel in noise.kraus_single_gate(target_qubit, gate_time) {
                            dm.apply_single_qubit_channel(target_qubit, &channel);
                        }
                    }
                },
                None => {}
            }
            self.inject_idle_noise(qr, &[target_qubit], gate_time);
        }
    }

    /// With idle noise on, let every qubit not in `busy` decay for `duration`.
    fn inject_idle_noise(&mut self, qr: &mut QuantumRegister, busy: &[u8], duration: f64) {
        if !self.idle_noise {
            return;
        }
        let Some(ref noise) = self.noise_model else { return };
        let kraus = noise.kraus_idle(duration);
        let n = qr.num_qubits();
        for q in (0..n).filter(|q| !busy.contains(q)) {
            match (self.noise_method, &mut *qr) {
                (Some(NoiseMethod::Trajectory), QuantumRegister::Pure(sv)) => {
                    crate::noise::trajectory::apply_kraus_to_statevector_single(
                        sv.amplitudes_mut(),
                        n,
                        q,
                        &kraus,
                        &mut self.rng,
                    );
                }
                (Some(_), QuantumRegister::Mixed(dm)) => dm.apply_single_qubit_channel(q, &kraus),
                // Density-matrix method: the gate noise already promoted it.
                (Some(NoiseMethod::DensityMatrix), QuantumRegister::Pure(_)) | (None, _) => {}
            }
        }
    }

    /// Apply post-gate noise to a quantum register for a two-qubit gate.
    fn inject_two_qubit_gate_noise(&mut self, qr: &mut QuantumRegister, qubit_a: u8, qubit_b: u8) {
        if let Some(ref noise) = self.noise_model {
            let gate_time = noise.two_gate_time();
            match self.noise_method {
                Some(NoiseMethod::DensityMatrix) => {
                    Self::ensure_density_matrix(qr);
                    let dm = Self::as_density_matrix_mut(qr);
                    noise.post_two_qubit_gate(dm, qubit_a, qubit_b, gate_time);
                }
                Some(NoiseMethod::Trajectory) => match qr {
                    QuantumRegister::Pure(sv) => {
                        let n = sv.num_qubits();
                        noise.trajectory_two_qubit_gate(
                            sv.amplitudes_mut(),
                            n,
                            qubit_a,
                            qubit_b,
                            gate_time,
                            &mut self.rng,
                        );
                    }
                    // Mixed: the channels trajectory_two_qubit_gate samples,
                    // in the same order, applied exactly.
                    QuantumRegister::Mixed(dm) => {
                        for channel in noise.kraus_two_qubit_per_qubit(gate_time) {
                            for q in [qubit_a, qubit_b] {
                                dm.apply_single_qubit_channel(q, &channel);
                            }
                        }
                        for channel in noise.kraus_two_qubit_gate(qubit_a, qubit_b, gate_time) {
                            dm.apply_two_qubit_channel(qubit_a, qubit_b, &channel);
                        }
                    }
                },
                None => {}
            }
            self.inject_idle_noise(qr, &[qubit_a, qubit_b], gate_time);
        }
    }

    /// Allocate a new handle and store the given state.
    fn alloc(&mut self, state: QuantumRegister) -> QRegHandle {
        let id = self.next_id;
        self.next_id += 1;
        self.states.insert(id, state);
        QRegHandle(id)
    }

    /// The error for a handle with no state.
    fn unknown_handle() -> CqamError {
        CqamError::UninitializedRegister { file: "Q".to_string(), index: 0 }
    }

    /// Get a reference to the state for a handle.
    fn get_state(&self, handle: QRegHandle) -> Result<&QuantumRegister, CqamError> {
        self.states.get(&handle.0).ok_or_else(Self::unknown_handle)
    }

    /// Apply `op` to `qr` in place, followed by the noise the model attaches
    /// to it, and return the purity after it given `purity` before it (if
    /// either is known). On error `qr` is unchanged.
    ///
    /// Every kernel and gate is unitary except INIT, whose result is pure;
    /// only noise changes the purity.
    fn apply_op_to(
        &mut self,
        qr: &mut QuantumRegister,
        op: &RegisterOp<'_>,
        purity: Option<f64>,
    ) -> Result<Option<f64>, CqamError> {
        let noiseless = self.noise_model.is_none();
        let after = match op {
            RegisterOp::Kernel { kernel: KernelId::Init, .. } if noiseless => Some(1.0),
            _ if noiseless => purity,
            _ => None,
        };
        match op {
            RegisterOp::Kernel { kernel, params } => {
                let k = self.build_kernel(*kernel, params, qr)?;
                if matches!(qr, QuantumRegister::Pure(_)) && !k.supports_statevector() {
                    // The kernel promotes the register to a density matrix.
                    self.check_density_matrix_size("QKERNEL", qr.num_qubits())?;
                }
                *qr = qr.apply_kernel(k.as_ref())?;
                if let Some(ref noise) = self.noise_model
                    && self.noise_method == Some(NoiseMethod::DensityMatrix)
                {
                    Self::ensure_density_matrix(qr);
                    noise.post_kernel(Self::as_density_matrix_mut(qr), 0, 0.0);
                }
            }
            RegisterOp::SingleGate { qubit, gate } => {
                qr.apply_single_qubit_gate(*qubit, &gate.try_matrix()?);
                self.inject_single_gate_noise(qr, *qubit);
            }
            RegisterOp::TwoQubitGate { qubit_a, qubit_b, gate } => {
                qr.apply_two_qubit_gate(*qubit_a, *qubit_b, &gate.matrix());
                self.inject_two_qubit_gate_noise(qr, *qubit_a, *qubit_b);
            }
            RegisterOp::CustomUnitary { unitary, dim } => {
                Self::check_custom_unitary(qr, unitary, *dim)?;
                qr.apply_unitary(unitary);
            }
        }
        Ok(after)
    }

    /// Fail unless `unitary` is a `dim` x `dim` unitary on `qr`'s space.
    fn check_custom_unitary(
        qr: &QuantumRegister,
        unitary: &[C64],
        dim: usize,
    ) -> Result<(), CqamError> {
        let qr_dim = qr.dimension();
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
        let qr = &self.states[&handle.0];
        let purity = match qr {
            QuantumRegister::Pure(_) => 1.0,
            QuantumRegister::Mixed(dm) => {
                *self.purities.entry(handle.0).or_insert_with(|| dm.purity())
            }
        };
        QOpResult { purity, num_qubits: qr.num_qubits() }
    }

    /// The purity of the state under `handle`, if known without computing it.
    fn known_purity(&self, handle: QRegHandle) -> Option<f64> {
        match self.states.get(&handle.0)? {
            QuantumRegister::Pure(_) => Some(1.0),
            QuantumRegister::Mixed(_) => self.purities.get(&handle.0).copied(),
        }
    }

    /// Store a state whose purity is `known` (if it is), returning its
    /// handle and metadata.
    fn alloc_result(
        &mut self,
        state: QuantumRegister,
        known: Option<f64>,
    ) -> (QRegHandle, QOpResult) {
        let handle = self.alloc(state);
        if let Some(purity) = known {
            self.purities.insert(handle.0, purity);
        }
        (handle, self.op_result(handle))
    }

    /// Remove the state under `handle`.
    fn take_state(&mut self, handle: QRegHandle) -> Result<QuantumRegister, CqamError> {
        self.purities.remove(&handle.0);
        self.states.remove(&handle.0).ok_or_else(Self::unknown_handle)
    }

    /// Build the kernel a QKERNEL/F/Z invocation runs on `qr`: the
    /// parameters are decoded and validated by [`KernelSpec::decode`].
    fn build_kernel(
        &self,
        kernel: KernelId,
        params: &KernelParams,
        qr: &QuantumRegister,
    ) -> Result<Box<dyn Kernel>, CqamError> {
        crate::kernel::from_spec(&KernelSpec::decode(kernel, params, qr.num_qubits())?)
    }

    /// Internal observe implementation (shared between observe and sample).
    fn observe_impl(
        &self,
        qr: &QuantumRegister,
        mode: ObserveMode,
        ctx0: usize,
        _ctx1: usize,
        rng: Option<&mut ChaCha8Rng>,
    ) -> Result<ObserveResult, CqamError> {
        match mode {
            ObserveMode::Dist => {
                let mut probs = qr.diagonal_probabilities();
                // Apply readout noise to the full probability vector
                if let Some(ref noise) = self.noise_model
                    && noise.has_readout_noise()
                {
                    noise.readout_noise(&mut probs, 0);
                }
                let dist_pairs: Vec<(u64, f64)> = probs
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| **p >= 1e-15)
                    .map(|(k, p)| (k as u64, *p))
                    .collect();
                Ok(ObserveResult::Dist(dist_pairs))
            }
            ObserveMode::Prob => {
                let dim = qr.dimension();
                if ctx0 >= dim {
                    return Err(CqamError::QuantumIndexOutOfRange {
                        instruction: "QOBSERVE/PROB".to_string(),
                        index: ctx0,
                        limit: dim,
                    });
                }
                let prob = qr.get_element(ctx0, ctx0).0;
                Ok(ObserveResult::Prob(prob))
            }
            ObserveMode::Sample => {
                let mut probs = qr.diagonal_probabilities();
                // Apply readout noise before sampling
                if let Some(ref noise) = self.noise_model
                    && noise.has_readout_noise()
                {
                    noise.readout_noise(&mut probs, 0);
                }
                let r: f64 = if let Some(rng) = rng {
                    rng.gen_range(0.0..1.0)
                } else {
                    rand::thread_rng().gen_range(0.0..1.0)
                };
                let mut cumulative = 0.0;
                let mut outcome = (probs.len() - 1) as i64;
                for (k, p) in probs.iter().enumerate() {
                    cumulative += p;
                    if r < cumulative {
                        outcome = k as i64;
                        break;
                    }
                }
                Ok(ObserveResult::Sample(outcome))
            }
        }
    }
}

impl Default for SimulationBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for SimulationBackend {
    fn clone(&self) -> Self {
        Self {
            states: self.states.clone(),
            purities: self.purities.clone(),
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

impl QuantumBackend for SimulationBackend {
    fn prep(
        &mut self,
        dist: DistId,
        num_qubits: u8,
        force_mixed: bool,
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        if force_mixed || self.force_density_matrix {
            let qubits = if dist == DistId::Bell { 2 } else { num_qubits };
            self.check_density_matrix_size("QPREP", qubits)?;
        }
        let mut qr = match dist {
            DistId::Uniform => QuantumRegister::new_uniform(num_qubits, force_mixed),
            DistId::Zero => QuantumRegister::new_zero_state(num_qubits, force_mixed),
            DistId::Bell => QuantumRegister::new_bell(force_mixed),
            DistId::Ghz => QuantumRegister::new_ghz(num_qubits, force_mixed)?,
        };
        // Prep noise: exact channels on a density matrix, or one sampled
        // trajectory of them on a statevector.
        if let Some(ref noise) = self.noise_model {
            match self.noise_method {
                Some(NoiseMethod::DensityMatrix) => {
                    Self::ensure_density_matrix(&mut qr);
                    let dm = Self::as_density_matrix_mut(&mut qr);
                    noise.prep_noise(dm);
                }
                Some(NoiseMethod::Trajectory) => match &mut qr {
                    QuantumRegister::Pure(sv) => {
                        let n = sv.num_qubits();
                        noise.trajectory_prep(sv.amplitudes_mut(), n, &mut self.rng);
                    }
                    QuantumRegister::Mixed(dm) => noise.prep_noise(dm),
                },
                None => {}
            }
        }
        Ok(self.alloc_result(qr, None))
    }

    fn prep_from_amplitudes(
        &mut self,
        amplitudes: &[C64],
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        if self.noise_needs_density_matrices() {
            self.check_density_matrix_size("QENCODE", amplitudes.len().trailing_zeros() as u8)?;
        }
        let qr = QuantumRegister::from_amplitudes(amplitudes.to_vec())?;
        Ok(self.alloc_result(qr, None))
    }

    fn prep_mixed(
        &mut self,
        ensemble: &[(f64, &[C64])],
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        if let Some((_, state)) = ensemble.first() {
            self.check_density_matrix_size("QMIXED", state.len().trailing_zeros() as u8)?;
        }
        let dm = DensityMatrix::from_mixture(ensemble)?;
        let qr = QuantumRegister::Mixed(dm);
        Ok(self.alloc_result(qr, None))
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
        let mut qr = self.get_state(handle)?.clone();
        let purity = self.apply_op_to(&mut qr, op, self.known_purity(handle))?;
        Ok(self.alloc_result(qr, purity))
    }

    fn apply_in_place(
        &mut self,
        handle: QRegHandle,
        ops: &[RegisterOp<'_>],
    ) -> Result<QOpResult, CqamError> {
        let mut purity = self.known_purity(handle);
        let mut qr = self.take_state(handle)?;
        let outcome = ops.iter().try_for_each(|op| {
            purity = self.apply_op_to(&mut qr, op, purity)?;
            Ok(())
        });
        self.states.insert(handle.0, qr);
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
        let qr = self.take_state(handle)?;
        let mut rng = self.rng.clone();
        let result = self.observe_impl(&qr, mode, ctx0, ctx1, Some(&mut rng));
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
        // Pre-check qubit bounds before removing
        {
            let qr = self.get_state(handle)?;
            if target_qubit >= qr.num_qubits() {
                return Err(CqamError::QuantumIndexOutOfRange {
                    instruction: "QMEAS".to_string(),
                    index: target_qubit as usize,
                    limit: qr.num_qubits() as usize,
                });
            }
        }

        let qr = self.take_state(handle)?;
        let (outcome, post_qr) = qr.measure_qubit_with_rng(target_qubit, &mut self.rng);
        let (new_handle, result) = self.alloc_result(post_qr, None);
        Ok((new_handle, MeasResult { outcome, purity: result.purity }))
    }

    fn tensor_product(
        &mut self,
        handle_a: QRegHandle,
        handle_b: QRegHandle,
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        // Pre-check both handles exist
        let qr_a = self.get_state(handle_a)?;
        let qr_b = self.get_state(handle_b)?;
        let mixed = matches!(qr_a, QuantumRegister::Mixed(_))
            || matches!(qr_b, QuantumRegister::Mixed(_))
            || self.noise_needs_density_matrices();
        if mixed {
            let qubits = qr_a.num_qubits().saturating_add(qr_b.num_qubits());
            self.check_density_matrix_size("QTENSOR", qubits)?;
        }

        let qr_a = self.take_state(handle_a)?;
        let qr_b = self.take_state(handle_b)?;

        let result_qr = qr_a.tensor_product(&qr_b)?;

        Ok(self.alloc_result(result_qr, None))
    }

    fn partial_trace(
        &mut self,
        handle: QRegHandle,
        num_qubits_a: u8,
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        let qr = self.get_state(handle)?;
        if num_qubits_a < qr.num_qubits() {
            // The reduced state is a density matrix: fail before allocating it.
            self.check_density_matrix_size("QPTRACE", num_qubits_a)?;
        }
        let result_qr = qr.partial_trace_b(num_qubits_a)?;
        Ok(self.alloc_result(result_qr, None))
    }

    fn reset_qubit(
        &mut self,
        handle: QRegHandle,
        target_qubit: u8,
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        // Pre-check bounds
        {
            let qr = self.get_state(handle)?;
            if target_qubit >= qr.num_qubits() {
                return Err(CqamError::QuantumIndexOutOfRange {
                    instruction: "QRESET".to_string(),
                    index: target_qubit as usize,
                    limit: qr.num_qubits() as usize,
                });
            }
        }

        let qr = self.take_state(handle)?;

        let (outcome, mut post_qr) = qr.measure_qubit_with_rng(target_qubit, &mut self.rng);
        if outcome == 1 {
            // Pauli-X to flip back to |0>
            #[rustfmt::skip]
            let x_gate: [C64; 4] = [
                C64(0.0, 0.0), C64(1.0, 0.0),
                C64(1.0, 0.0), C64(0.0, 0.0),
            ];
            post_qr.apply_single_qubit_gate(target_qubit, &x_gate);
        }

        Ok(self.alloc_result(post_qr, None))
    }

    fn prep_product_state(
        &mut self,
        handle: QRegHandle,
        amplitudes: &[(C64, C64)],
    ) -> Result<(QRegHandle, QOpResult), CqamError> {
        let mut qr = self.take_state(handle)?;

        let n = qr.num_qubits() as usize;
        if amplitudes.len() > n {
            return Err(CqamError::QuantumIndexOutOfRange {
                instruction: "prep_product_state".to_string(),
                index: amplitudes.len(),
                limit: n,
            });
        }

        // Apply U3 gate per qubit via single-qubit gate application.
        // For each qubit, compute U3(theta, phi, lambda) from (alpha, beta)
        // and apply the unitary [[cos(t/2), -e^{i*l}*sin(t/2)],
        //                         [e^{i*p}*sin(t/2), e^{i*(p+l)}*cos(t/2)]]
        for (i, &(alpha, beta)) in amplitudes.iter().enumerate() {
            let alpha_abs = (alpha.0 * alpha.0 + alpha.1 * alpha.1).sqrt();
            let eps = 1e-12;

            let (theta, phi, lambda) = if alpha_abs < eps {
                (std::f64::consts::PI, beta.1.atan2(beta.0), 0.0)
            } else {
                let theta = 2.0 * alpha_abs.acos();
                let phi = beta.1.atan2(beta.0);
                let lambda = -(alpha.1.atan2(alpha.0));
                (theta, phi, lambda)
            };

            // Build U3 matrix:
            // U3 = [[cos(t/2), -e^{i*l}*sin(t/2)],
            //        [e^{i*p}*sin(t/2), e^{i*(p+l)}*cos(t/2)]]
            let ct = (theta / 2.0).cos();
            let st = (theta / 2.0).sin();
            let (cos_l, sin_l) = (lambda.cos(), lambda.sin());
            let (cos_p, sin_p) = (phi.cos(), phi.sin());
            let pl = phi + lambda;
            let (cos_pl, sin_pl) = (pl.cos(), pl.sin());

            let gate: [C64; 4] = [
                C64(ct, 0.0),
                C64(-cos_l * st, -sin_l * st),
                C64(cos_p * st, sin_p * st),
                C64(cos_pl * ct, sin_pl * ct),
            ];

            qr.apply_single_qubit_gate(i as u8, &gate);
            self.inject_single_gate_noise(&mut qr, i as u8);
        }

        Ok(self.alloc_result(qr, None))
    }

    fn apply_teleportation_noise(&mut self, handle: QRegHandle) -> Result<(), CqamError> {
        // Extract fidelity and method before borrowing states mutably
        let (fidelity, method) = match self.noise_model {
            Some(ref noise) => (noise.bell_pair_fidelity(), self.noise_method),
            None => return Ok(()),
        };
        if fidelity >= 1.0 {
            return Ok(());
        }
        let p = 1.0 - fidelity; // depolarizing parameter
        let kraus = channels::depolarizing_single(p);
        self.purities.remove(&handle.0);
        let qr = self
            .states
            .get_mut(&handle.0)
            .ok_or_else(|| CqamError::UninitializedRegister { file: "Q".to_string(), index: 0 })?;
        let n = qr.num_qubits();
        match method {
            Some(NoiseMethod::DensityMatrix) => {
                Self::ensure_density_matrix(qr);
                let dm = Self::as_density_matrix_mut(qr);
                for q in 0..n {
                    dm.apply_single_qubit_channel(q, &kraus);
                }
            }
            Some(NoiseMethod::Trajectory) => match qr {
                QuantumRegister::Pure(sv) => {
                    for q in 0..n {
                        crate::noise::trajectory::apply_kraus_to_statevector_single(
                            sv.amplitudes_mut(),
                            n,
                            q,
                            &kraus,
                            &mut self.rng,
                        );
                    }
                }
                QuantumRegister::Mixed(dm) => {
                    for q in 0..n {
                        dm.apply_single_qubit_channel(q, &kraus);
                    }
                }
            },
            None => {}
        }
        Ok(())
    }

    fn clone_state(&mut self, handle: QRegHandle) -> Result<QRegHandle, CqamError> {
        let qr = self.get_state(handle)?.clone();
        Ok(self.alloc(qr))
    }

    fn replace_state(&mut self, dst: QRegHandle, src: QRegHandle) -> Result<(), CqamError> {
        if !self.states.contains_key(&dst.0) {
            return Err(Self::unknown_handle());
        }
        let purity = self.known_purity(src);
        let qr = self.take_state(src)?;
        self.take_state(dst)?;
        self.states.insert(dst.0, qr);
        if let Some(purity) = purity {
            self.purities.insert(dst.0, purity);
        }
        Ok(())
    }

    fn release(&mut self, handle: QRegHandle) {
        let _ = self.take_state(handle);
    }

    fn num_qubits(&self, handle: QRegHandle) -> Result<u8, CqamError> {
        Ok(self.get_state(handle)?.num_qubits())
    }

    fn dimension(&self, handle: QRegHandle) -> Result<usize, CqamError> {
        Ok(self.get_state(handle)?.dimension())
    }

    fn max_qubits(&self) -> u8 {
        if self.force_density_matrix { MAX_QUBITS } else { MAX_SV_QUBITS }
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

    fn set_rng_seed(&mut self, seed: u64) {
        self.rng = ChaCha8Rng::seed_from_u64(seed);
    }

    fn purity(&self, handle: QRegHandle) -> Result<f64, CqamError> {
        let state = self.get_state(handle)?;
        Ok(self.known_purity(handle).unwrap_or_else(|| state.purity()))
    }

    fn is_pure(&self, handle: QRegHandle) -> Result<bool, CqamError> {
        let state = self.get_state(handle)?;
        Ok(matches!(state, QuantumRegister::Pure(_)))
    }

    fn diagonal_probabilities(&self, handle: QRegHandle) -> Result<Vec<f64>, CqamError> {
        let state = self.get_state(handle)?;
        Ok(state.diagonal_probabilities())
    }

    fn get_element(&self, handle: QRegHandle, row: usize, col: usize) -> Result<C64, CqamError> {
        let state = self.get_state(handle)?;
        check_basis_index(col, state.dimension())?;
        check_basis_index(row, state.dimension())?;
        Ok(state.get_element(row, col))
    }

    fn amplitude(&self, handle: QRegHandle, index: usize) -> Result<C64, CqamError> {
        let state = self.get_state(handle)?;
        check_basis_index(index, state.dimension())?;
        Ok(match state {
            QuantumRegister::Pure(sv) => sv.amplitude(index),
            QuantumRegister::Mixed(dm) => C64(dm.get(index, index).0.sqrt(), 0.0),
        })
    }

    fn probabilities_in(
        &self,
        handle: QRegHandle,
        range: Range<usize>,
    ) -> Result<Vec<f64>, CqamError> {
        let state = self.get_state(handle)?;
        check_basis_range(&range, state.dimension())?;
        Ok(match state {
            QuantumRegister::Pure(sv) => {
                sv.amplitudes()[range].iter().map(|a| a.norm_sq()).collect()
            }
            QuantumRegister::Mixed(dm) => range.map(|k| dm.get(k, k).0).collect(),
        })
    }

    fn amplitudes_in(
        &self,
        handle: QRegHandle,
        range: Range<usize>,
    ) -> Result<Vec<C64>, CqamError> {
        let state = self.get_state(handle)?;
        check_basis_range(&range, state.dimension())?;
        Ok(match state {
            QuantumRegister::Pure(sv) => sv.amplitudes()[range].to_vec(),
            QuantumRegister::Mixed(dm) => range.map(|k| C64(dm.get(k, k).0.sqrt(), 0.0)).collect(),
        })
    }

    fn row_elements(
        &self,
        handle: QRegHandle,
        row: usize,
        cols: Range<usize>,
    ) -> Result<Vec<C64>, CqamError> {
        let state = self.get_state(handle)?;
        check_basis_index(row, state.dimension())?;
        check_basis_range(&cols, state.dimension())?;
        Ok(match state {
            QuantumRegister::Pure(sv) => {
                let a = sv.amplitude(row);
                sv.amplitudes()[cols].iter().map(|b| a * b.conj()).collect()
            }
            QuantumRegister::Mixed(dm) => dm.row(row)[cols].to_vec(),
        })
    }
}
