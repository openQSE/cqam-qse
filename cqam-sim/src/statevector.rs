//! Pure-state quantum register represented as a statevector.
//!
//! Stores |psi> = sum_k alpha_k |k> as a `Vec<C64>` of length 2^num_qubits.
//! All operations preserve normalization: sum_k |alpha_k|^2 = 1.
//!
//! Advantages over DensityMatrix for pure states:
//! - O(2^n) memory vs O(4^n)
//! - O(2^n) per gate application vs O(4^n)
//!
//! Limitations:
//! - Cannot represent mixed states
//! - Measurement produces a new Statevector (projective)
//! - Partial trace requires conversion to DensityMatrix

use crate::complex::C64;
use crate::density_matrix::DensityMatrix;
use cqam_core::error::CqamError;
use cqam_core::quantum_state::QuantumState;
use cqam_core::sampling::pick;
use cqam_engine::prim::Prim;
use rand::Rng;

use crate::constants::{EF_EPSILON, MAX_QUBITS, MAX_SV_QUBITS, SF_EPSILON};
use crate::par;

/// Pure-state quantum register represented as a statevector.
#[derive(Debug, Clone)]
pub struct Statevector {
    num_qubits: u8,
    amplitudes: Vec<C64>,
}

// =============================================================================
// Construction
// =============================================================================

impl Statevector {
    /// Create the computational zero state |0...0>.
    pub fn new_zero_state(num_qubits: u8) -> Self {
        assert!(
            (1..=MAX_SV_QUBITS).contains(&num_qubits),
            "num_qubits must be 1..={}, got {}",
            MAX_SV_QUBITS,
            num_qubits
        );
        let dim = 1usize << num_qubits;
        let mut amplitudes = vec![C64::ZERO; dim];
        amplitudes[0] = C64::ONE;
        Self { num_qubits, amplitudes }
    }

    /// Create the uniform superposition H^n|0...0>.
    pub fn new_uniform(num_qubits: u8) -> Self {
        assert!(
            (1..=MAX_SV_QUBITS).contains(&num_qubits),
            "num_qubits must be 1..={}, got {}",
            MAX_SV_QUBITS,
            num_qubits
        );
        let dim = 1usize << num_qubits;
        let amp = 1.0 / (dim as f64).sqrt();
        let amplitudes = vec![C64(amp, 0.0); dim];
        Self { num_qubits, amplitudes }
    }

    /// Create the Bell pair (|00> + |11>)/sqrt(2) on qubits 0 and 1 of
    /// `num_qubits`, the others |0>: (|00...0> + |110...0>)/sqrt(2), qubit 0
    /// being the most significant bit.
    ///
    /// Returns Err if num_qubits < 2 or > MAX_SV_QUBITS.
    pub fn new_bell(num_qubits: u8) -> Result<Self, CqamError> {
        if !(2..=MAX_SV_QUBITS).contains(&num_qubits) {
            return Err(CqamError::QubitLimitExceeded {
                instruction: "Statevector::new_bell".to_string(),
                required: num_qubits,
                max: MAX_SV_QUBITS,
            });
        }
        let inv_sqrt2 = 1.0 / 2.0_f64.sqrt();
        let mut amplitudes = vec![C64::ZERO; 1usize << num_qubits];
        amplitudes[0] = C64(inv_sqrt2, 0.0);
        amplitudes[0b11 << (num_qubits - 2)] = C64(inv_sqrt2, 0.0);
        Ok(Self { num_qubits, amplitudes })
    }

    /// Create a GHZ state (|0...0> + |1...1>)/sqrt(2).
    ///
    /// Returns Err if num_qubits < 2 or > MAX_SV_QUBITS.
    pub fn new_ghz(num_qubits: u8) -> Result<Self, CqamError> {
        if !(2..=MAX_SV_QUBITS).contains(&num_qubits) {
            return Err(CqamError::QubitLimitExceeded {
                instruction: "Statevector::new_ghz".to_string(),
                required: num_qubits,
                max: MAX_SV_QUBITS,
            });
        }
        let dim = 1usize << num_qubits;
        let inv_sqrt2 = 1.0 / 2.0_f64.sqrt();
        let mut amplitudes = vec![C64::ZERO; dim];
        amplitudes[0] = C64(inv_sqrt2, 0.0);
        amplitudes[dim - 1] = C64(inv_sqrt2, 0.0);
        Ok(Self { num_qubits, amplitudes })
    }

    /// Construct from an explicit amplitude vector.
    ///
    /// The length must be a power of 2 and the vector will be normalized; a
    /// zero vector, or one with a non-finite norm, is an error.
    pub fn from_amplitudes(amplitudes: Vec<C64>) -> Result<Self, CqamError> {
        let len = amplitudes.len();
        if len == 0 || (len & (len - 1)) != 0 {
            return Err(CqamError::TypeMismatch {
                instruction: "Statevector::from_amplitudes".to_string(),
                detail: format!("amplitude vector length {} is not a power of 2", len),
            });
        }
        let num_qubits = len.trailing_zeros() as u8;
        if num_qubits > MAX_SV_QUBITS {
            return Err(CqamError::QubitLimitExceeded {
                instruction: "Statevector::from_amplitudes".to_string(),
                required: num_qubits,
                max: MAX_SV_QUBITS,
            });
        }

        // Normalize; a zero vector has no state to normalize to.
        let norm_sq: f64 = amplitudes.iter().map(|z| z.norm_sq()).sum();
        let norm = norm_sq.sqrt();
        if !(norm > 1e-30 && norm.is_finite()) {
            return Err(CqamError::TypeMismatch {
                instruction: "Statevector::from_amplitudes".to_string(),
                detail: format!("statevector norm {} is zero or not finite", norm),
            });
        }
        let amplitudes = if (norm - 1.0).abs() > 1e-12 {
            amplitudes.iter().map(|z| z.scale(1.0 / norm)).collect()
        } else {
            amplitudes
        };

        Ok(Self { num_qubits, amplitudes })
    }
}

// =============================================================================
// Element Access
// =============================================================================

impl Statevector {
    /// Get the amplitude of basis state |k>.
    #[inline]
    pub fn amplitude(&self, k: usize) -> C64 {
        self.amplitudes[k]
    }

    /// Get a reference to the full amplitude vector.
    #[inline]
    pub fn amplitudes(&self) -> &[C64] {
        &self.amplitudes
    }

    /// Get a mutable reference to the full amplitude vector.
    /// Used internally for trajectory noise injection.
    #[inline]
    pub fn amplitudes_mut(&mut self) -> &mut [C64] {
        &mut self.amplitudes
    }

    /// Number of qubits.
    #[inline]
    pub fn num_qubits(&self) -> u8 {
        self.num_qubits
    }

    /// Hilbert space dimension: 2^num_qubits.
    #[inline]
    pub fn dimension(&self) -> usize {
        1 << self.num_qubits
    }
}

// =============================================================================
// Unitary Application
// =============================================================================

impl Statevector {
    /// Apply `prim` in place with the engine's CPU kernels. The caller has
    /// checked the qubits.
    fn apply_prim(&mut self, prim: &Prim) {
        cqam_engine::cpu::apply_pure(&mut self.amplitudes, self.num_qubits, prim)
            .expect("the caller checked the operation");
    }

    /// Apply a unitary transformation in place: |psi'> = U|psi>, in
    /// O(dim^2).
    ///
    /// The `unitary` slice must contain dim*dim elements in row-major order.
    ///
    /// # Panics
    /// Panics if `unitary.len() != dim * dim`.
    pub fn apply_unitary(&mut self, unitary: &[C64]) {
        let dim = self.dimension();
        assert_eq!(
            unitary.len(),
            dim * dim,
            "Unitary size mismatch: expected {}, got {}",
            dim * dim,
            unitary.len()
        );
        let targets = (0..self.num_qubits).collect();
        self.apply_prim(&Prim::Mat { targets, controls: vec![], m: unitary.to_vec() });
    }

    /// Apply a single-qubit gate to a specific qubit, in place, in O(2^n).
    ///
    /// # Panics
    /// Panics if `target >= self.num_qubits`.
    pub fn apply_single_qubit_gate(&mut self, target: u8, gate: &[C64; 4]) {
        assert!(
            target < self.num_qubits,
            "target qubit {} out of range for {}-qubit system",
            target,
            self.num_qubits
        );
        self.apply_prim(&Prim::Mat { targets: vec![target], controls: vec![], m: gate.to_vec() });
    }

    /// Apply a two-qubit gate to specific control and target qubits, in
    /// place, in O(2^n).
    ///
    /// The `gate` parameter is a 4x4 unitary matrix in row-major order, on
    /// the basis (ctrl, tgt) = 00, 01, 10, 11.
    ///
    /// # Panics
    /// Panics if ctrl or tgt >= num_qubits, or if ctrl == tgt.
    pub fn apply_two_qubit_gate(&mut self, ctrl: u8, tgt: u8, gate: &[C64; 16]) {
        let n = self.num_qubits;
        assert!(
            ctrl < n && tgt < n,
            "qubit indices ({}, {}) out of range for {}-qubit system",
            ctrl,
            tgt,
            n
        );
        assert!(ctrl != tgt, "ctrl ({}) must differ from tgt ({})", ctrl, tgt);
        self.apply_prim(&Prim::Mat {
            targets: vec![ctrl, tgt],
            controls: vec![],
            m: gate.to_vec(),
        });
    }
}

// =============================================================================
// Measurement
// =============================================================================

impl Statevector {
    /// Measure a single qubit using a caller-supplied RNG, returning (outcome, post-measurement state).
    pub fn measure_qubit_with_rng(&self, target: u8, rng: &mut impl Rng) -> (u8, Statevector) {
        self.measure_qubit_with_uniform(target, rng.r#gen())
    }

    /// Measure qubit `target` given a uniform draw `r` in [0, 1): the outcome
    /// is 0 when `r` < P(0). The rest is [`Statevector::measure_qubit_with_rng`].
    pub fn measure_qubit_with_uniform(&self, target: u8, r: f64) -> (u8, Statevector) {
        let n = self.num_qubits as usize;
        let dim = self.dimension();
        assert!(
            (target as usize) < n,
            "target qubit {} out of range for {}-qubit system",
            target,
            n
        );

        let bit = n - 1 - target as usize;
        let mask = 1usize << bit;

        // Compute p(0)
        let p0 = par::ordered_sum(dim, 0.0, |k| {
            if k & mask == 0 { self.amplitudes[k].norm_sq() } else { 0.0 }
        })
        .clamp(0.0, 1.0);
        let p1 = 1.0 - p0;

        // Sample outcome
        let outcome: u8 = if r < p0 { 0 } else { 1 };
        let p_outcome = if outcome == 0 { p0 } else { p1 };

        // Project and renormalize
        let outcome_bit = if outcome == 0 { 0 } else { mask };
        let inv_norm = if p_outcome > 1e-30 { 1.0 / p_outcome.sqrt() } else { 1.0 };
        let result = par::map(dim, |k| {
            if (k & mask) != outcome_bit { C64::ZERO } else { self.amplitudes[k].scale(inv_norm) }
        });

        (outcome, Statevector { num_qubits: self.num_qubits, amplitudes: result })
    }

    /// Measure all qubits with a draw from `rng`, returning (outcome,
    /// collapsed state).
    pub fn measure_all(&self, rng: &mut impl Rng) -> (u64, Statevector) {
        let dim = self.dimension();
        let probs = self.diagonal_probabilities();
        let r: f64 = rng.r#gen();

        let outcome = pick(probs, r).unwrap_or(dim - 1);

        // Collapsed state
        let mut amplitudes = vec![C64::ZERO; dim];
        amplitudes[outcome] = C64::ONE;

        (outcome as u64, Statevector { num_qubits: self.num_qubits, amplitudes })
    }

    /// Deterministic measurement: argmax of |alpha_k|^2.
    pub fn measure_deterministic(&self) -> u64 {
        let mut max_idx = 0;
        let mut max_prob = f64::NEG_INFINITY;
        for (k, amp) in self.amplitudes.iter().enumerate() {
            let p = amp.norm_sq();
            if p > max_prob {
                max_prob = p;
                max_idx = k;
            }
        }
        max_idx as u64
    }

    /// Extract diagonal probabilities: |alpha_k|^2 for each k.
    pub fn diagonal_probabilities(&self) -> Vec<f64> {
        par::map(self.dimension(), |k| self.amplitudes[k].norm_sq())
    }
}

// =============================================================================
// Metrics and Conversion
// =============================================================================

impl Statevector {
    /// Purity is always 1.0 for a pure state.
    pub fn purity(&self) -> f64 {
        1.0
    }

    /// Convert to a DensityMatrix: rho = |psi><psi|.
    ///
    /// This is O(4^n) and should be avoided for large n.
    pub fn to_density_matrix(&self) -> DensityMatrix {
        DensityMatrix::from_statevector(&self.amplitudes)
            .expect("Statevector should always produce a valid DensityMatrix")
    }

    /// Tensor product: |psi_A> tensor |psi_B>.
    ///
    /// Returns Err if the combined qubit count exceeds MAX_SV_QUBITS.
    pub fn tensor_product(&self, other: &Statevector) -> Result<Statevector, CqamError> {
        let n_total = self.num_qubits + other.num_qubits;
        if n_total > MAX_SV_QUBITS {
            return Err(CqamError::QubitLimitExceeded {
                instruction: "Statevector::tensor_product".to_string(),
                required: n_total,
                max: MAX_SV_QUBITS,
            });
        }

        let dim_a = self.dimension();
        let dim_b = other.dimension();

        let amplitudes =
            par::map(dim_a * dim_b, |x| self.amplitudes[x / dim_b] * other.amplitudes[x % dim_b]);

        Ok(Statevector { num_qubits: n_total, amplitudes })
    }

    /// Partial trace over subsystem B, returning the reduced density matrix rho_A.
    ///
    /// For a pure state |psi> of n qubits, subsystem A = first `num_qubits_a` qubits,
    /// subsystem B = remaining (n - num_qubits_a) qubits.
    ///
    /// `rho_A[i,j] = sum_k psi[i*dim_b + k] * conj(psi[j*dim_b + k])`
    ///
    /// This is O(dim_a^2 * dim_b) and does NOT require building the full density matrix.
    pub fn partial_trace_b(&self, num_qubits_a: u8) -> Result<DensityMatrix, CqamError> {
        if num_qubits_a == 0 || num_qubits_a >= self.num_qubits {
            return Err(CqamError::TypeMismatch {
                instruction: "Statevector::partial_trace_b".to_string(),
                detail: format!(
                    "num_qubits_a must be 1..{}, got {}",
                    self.num_qubits, num_qubits_a
                ),
            });
        }
        // Refuse before allocating the dim_a^2 result, not after.
        if num_qubits_a > MAX_QUBITS {
            return Err(CqamError::QubitLimitExceeded {
                instruction: "Statevector::partial_trace_b".to_string(),
                required: num_qubits_a,
                max: MAX_QUBITS,
            });
        }

        let dim_a = 1usize << num_qubits_a;
        let dim_b = 1usize << (self.num_qubits - num_qubits_a);

        let amps = &self.amplitudes;
        let rho_a = par::map(dim_a * dim_a, |x| {
            let (i, j) = (x / dim_a, x % dim_a);
            (0..dim_b)
                .fold(C64::ZERO, |sum, k| sum + amps[i * dim_b + k] * amps[j * dim_b + k].conj())
        });

        DensityMatrix::from_raw(num_qubits_a, rho_a)
    }

    /// Returns true if the state is in superposition in the computational basis.
    ///
    /// A state is in superposition iff more than one computational basis state
    /// has nonzero probability (|psi_k|^2 > SF_EPSILON). Returns false for single
    /// basis states (measurement outcome is deterministic).
    ///
    /// Cost: O(2^n) worst case, O(1) best case (early exit after second nonzero).
    pub fn is_in_superposition(&self) -> bool {
        let mut nonzero_count = 0usize;
        for amp in &self.amplitudes {
            if amp.0 * amp.0 + amp.1 * amp.1 > SF_EPSILON {
                nonzero_count += 1;
                if nonzero_count > 1 {
                    return true;
                }
            }
        }
        false
    }

    /// Returns true if any qubit is entangled with the rest of the register.
    ///
    /// Uses single-qubit reduced purity scan: for each qubit k, compute the
    /// 2x2 reduced density matrix by tracing out all other qubits, then check
    /// if purity < 1 - epsilon.
    ///
    /// O(2^n) best case (early exit on first entangled qubit),
    /// O(n * 2^n) worst case. Zero heap allocation.
    pub fn is_any_qubit_entangled(&self) -> bool {
        let n = self.num_qubits as usize;
        if n < 2 {
            return false;
        }
        let dim = self.dimension();
        let amps = &self.amplitudes;

        for k in 0..n {
            // Bit position for qubit k (MSB-first convention matching gate application)
            let bit = n - 1 - k;
            let mask = 1usize << bit;

            let mut rho_00: f64 = 0.0;
            let mut rho_11: f64 = 0.0;
            let mut rho_01_re: f64 = 0.0;
            let mut rho_01_im: f64 = 0.0;

            // Iterate over all 2^(n-1) basis-state pairs where bit `bit` is 0
            for j0 in 0..dim {
                if j0 & mask != 0 {
                    continue;
                }
                let j1 = j0 | mask;
                let a0 = amps[j0]; // psi[j0]
                let a1 = amps[j1]; // psi[j1]

                // rho_00 += |psi[j0]|^2
                rho_00 += a0.0 * a0.0 + a0.1 * a0.1;
                // rho_11 += |psi[j1]|^2
                rho_11 += a1.0 * a1.0 + a1.1 * a1.1;
                // rho_01 += psi[j0] * conj(psi[j1])
                rho_01_re += a0.0 * a1.0 + a0.1 * a1.1;
                rho_01_im += a0.1 * a1.0 - a0.0 * a1.1;
            }

            // purity = rho_00^2 + rho_11^2 + 2*|rho_01|^2
            let purity = rho_00 * rho_00
                + rho_11 * rho_11
                + 2.0 * (rho_01_re * rho_01_re + rho_01_im * rho_01_im);

            if purity < 1.0 - EF_EPSILON {
                return true;
            }
        }
        false
    }

    /// Compute the minimum single-qubit reduced purity across all qubits.
    ///
    /// Returns 1.0 for product states, 0.5 for maximally entangled states
    /// (Bell/GHZ). Useful for diagnostics and testing.
    pub fn min_single_qubit_purity(&self) -> f64 {
        let n = self.num_qubits as usize;
        if n < 2 {
            return 1.0;
        }
        let dim = self.dimension();
        let amps = &self.amplitudes;
        let mut min_purity = 1.0_f64;

        for k in 0..n {
            let bit = n - 1 - k;
            let mask = 1usize << bit;

            let mut rho_00: f64 = 0.0;
            let mut rho_11: f64 = 0.0;
            let mut rho_01_re: f64 = 0.0;
            let mut rho_01_im: f64 = 0.0;

            for j0 in 0..dim {
                if j0 & mask != 0 {
                    continue;
                }
                let j1 = j0 | mask;
                let a0 = amps[j0];
                let a1 = amps[j1];

                rho_00 += a0.0 * a0.0 + a0.1 * a0.1;
                rho_11 += a1.0 * a1.0 + a1.1 * a1.1;
                rho_01_re += a0.0 * a1.0 + a0.1 * a1.1;
                rho_01_im += a0.1 * a1.0 - a0.0 * a1.1;
            }

            let purity = rho_00 * rho_00
                + rho_11 * rho_11
                + 2.0 * (rho_01_re * rho_01_re + rho_01_im * rho_01_im);

            if purity < min_purity {
                min_purity = purity;
            }
        }
        min_purity
    }

    /// Convert to a DensityMatrix: rho = |psi><psi|.
    ///
    /// Returns Err if the qubit count exceeds the DensityMatrix limit.
    pub fn try_to_density_matrix(&self) -> Result<DensityMatrix, CqamError> {
        DensityMatrix::from_statevector(&self.amplitudes)
    }
}

// =============================================================================
// QuantumState trait implementation
// =============================================================================

impl QuantumState for Statevector {
    fn num_qubits(&self) -> u8 {
        self.num_qubits
    }

    fn dimension(&self) -> usize {
        Statevector::dimension(self)
    }

    fn diagonal_probabilities(&self) -> Vec<f64> {
        Statevector::diagonal_probabilities(self)
    }

    fn purity(&self) -> f64 {
        1.0
    }
}
