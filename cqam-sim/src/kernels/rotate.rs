//! Diagonal rotation kernel (kernel_id = 5).
//!
//! Constructs a diagonal unitary where each basis state |k> acquires a
//! k-dependent phase: `U[k][k] = exp(i * theta * k)`. Off-diagonal entries
//! are zero.
//!
//! Properties:
//! - Unitary: U^dagger U = I (diagonal with unit-modulus entries).
//! - Preserves diagonal probabilities (`|U[k][k]|^2 = 1` for all k).
//! - Modifies off-diagonal coherences of the density matrix.
//! - theta = 0 => U = I (identity).
//! - theta = 2*pi/dim => primitive dim-th root of unity ramp.

use crate::complex::C64;
use crate::density_matrix::DensityMatrix;
use crate::kernel::Kernel;
use crate::par;
use crate::statevector::Statevector;
use cqam_core::error::CqamError;

/// Diagonal rotation kernel parameterized by angle theta.
///
/// Constructed by the QKERNELF executor with `theta = F[fctx0]`.
pub struct Rotate {
    /// Rotation angle in radians. No range restriction; exp(i*theta)
    /// naturally wraps around with period 2*pi.
    pub theta: f64,
}

impl Rotate {
    /// The diagonal entry `U[k][k] = exp(i * theta * k)`.
    fn phase(&self, k: usize) -> C64 {
        C64::exp_i(self.theta * (k as f64))
    }
}

impl Kernel for Rotate {
    /// Apply the diagonal rotation: rho' = U rho U^dagger, by
    /// DensityMatrix::apply_diagonal_unitary.
    fn apply(&self, input: &DensityMatrix) -> Result<DensityMatrix, CqamError> {
        let phases = par::map(input.dimension(), |k| self.phase(k));
        let mut result = input.clone();
        result.apply_diagonal_unitary(&phases);
        Ok(result)
    }

    fn supports_statevector(&self) -> bool {
        true
    }

    fn apply_sv(&self, input: &Statevector) -> Result<Statevector, CqamError> {
        let amps = input.amplitudes();
        let result = par::map(amps.len(), |k| self.phase(k) * amps[k]);
        Ok(Statevector::from_amplitudes(result).expect("a diagonal rotation is unitary"))
    }
}
