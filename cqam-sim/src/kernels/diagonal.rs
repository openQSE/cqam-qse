//! Diagonal unitary kernel (kernel_id = 9).
//!
//! Applies an arbitrary diagonal unitary matrix whose entries are provided
//! as a vector of complex numbers read from CMEM. Each entry d_k multiplies
//! basis state |k>: the statevector transform is `psi'[k] = d_k * psi[k]`,
//! and the density matrix transform is `rho'[i][j] = d_i * rho[i][j] * conj(d_j)`.
//!
//! Unlike Rotate and PhaseShift, which compute diagonal entries from a
//! formula, this kernel reads entries from CMEM, allowing fully arbitrary
//! diagonal unitaries.

use crate::complex::C64;
use crate::density_matrix::DensityMatrix;
use crate::kernel::Kernel;
use crate::statevector::Statevector;
use cqam_core::error::CqamError;
use rayon::prelude::*;

use crate::constants::PAR_THRESHOLD;

/// Diagonal unitary kernel (kernel_id = 9).
///
/// Applies an arbitrary diagonal unitary matrix whose entries are
/// provided as a vector of complex numbers. Each entry d_k multiplies
/// basis state |k>: the statevector transform is `psi'[k] = d_k * psi[k]`,
/// and the density matrix transform is `rho'[i][j] = d_i * rho[i][j] * conj(d_j)`.
///
/// Unlike Rotate and PhaseShift, which compute diagonal entries from a
/// formula, this kernel reads entries from CMEM, allowing fully arbitrary
/// diagonal unitaries.
pub struct DiagonalUnitary {
    /// The diagonal entries d_0, d_1, ..., d_{dim-1}.
    /// Each entry must have unit modulus (within
    /// [`UNIT_MODULUS_TOLERANCE`]) for the matrix to be unitary; the kernel
    /// refuses to apply otherwise.
    /// Length must equal the dimension of the quantum register.
    pub diagonal: Vec<C64>,
}

/// Largest accepted deviation of |d_k| from 1.
pub const UNIT_MODULUS_TOLERANCE: f64 = 1e-9;

impl DiagonalUnitary {
    /// Build the kernel, failing unless every entry has unit modulus.
    pub fn new(diagonal: Vec<C64>) -> Result<Self, CqamError> {
        let kernel = Self { diagonal };
        kernel.check_unit_modulus()?;
        Ok(kernel)
    }

    /// Fail unless |d_k| = 1 for every entry. A non-unitary diagonal would
    /// make the two paths disagree: the statevector result is renormalized,
    /// the density matrix is not.
    fn check_unit_modulus(&self) -> Result<(), CqamError> {
        for (k, d) in self.diagonal.iter().enumerate() {
            let modulus = d.norm();
            // Written so that a NaN modulus is rejected too.
            let unit = (modulus - 1.0).abs() <= UNIT_MODULUS_TOLERANCE;
            if !unit {
                return Err(CqamError::TypeMismatch {
                    instruction: "QKERNEL/DIAGONAL_UNITARY".to_string(),
                    detail: format!(
                        "entry {} = ({}, {}) has modulus {}, not 1",
                        k, d.0, d.1, modulus
                    ),
                });
            }
        }
        Ok(())
    }
}

impl Kernel for DiagonalUnitary {
    fn apply(&self, input: &DensityMatrix) -> Result<DensityMatrix, CqamError> {
        let dim = input.dimension();
        if self.diagonal.len() != dim {
            return Err(CqamError::TypeMismatch {
                instruction: "QKERNEL/DIAGONAL_UNITARY".to_string(),
                detail: format!(
                    "diagonal has {} entries but register dimension is {}",
                    self.diagonal.len(),
                    dim
                ),
            });
        }
        self.check_unit_modulus()?;
        let mut result = input.clone();
        result.apply_diagonal_unitary(&self.diagonal);
        Ok(result)
    }

    fn supports_statevector(&self) -> bool {
        true
    }

    fn apply_sv(&self, input: &Statevector) -> Result<Statevector, CqamError> {
        let dim = input.dimension();
        if self.diagonal.len() != dim {
            return Err(CqamError::TypeMismatch {
                instruction: "QKERNEL/DIAGONAL_UNITARY".to_string(),
                detail: format!(
                    "diagonal has {} entries but register dimension is {}",
                    self.diagonal.len(),
                    dim
                ),
            });
        }
        self.check_unit_modulus()?;
        let amps = input.amplitudes();
        let diag = &self.diagonal;
        let result_amps: Vec<C64> = if dim >= PAR_THRESHOLD {
            amps.par_iter().zip(diag.par_iter()).map(|(&a, &d)| d * a).collect()
        } else {
            amps.iter().zip(diag.iter()).map(|(&a, &d)| d * a).collect()
        };
        Ok(Statevector::from_amplitudes(result_amps)
            .expect("DiagonalUnitary apply_sv produced invalid amplitudes"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_unit_entries_are_rejected_on_both_paths() {
        let scaled = vec![C64::ONE, C64(2.0, 0.0)];
        assert!(DiagonalUnitary::new(scaled.clone()).is_err());

        // Built directly, the kernel still refuses on both paths (the
        // statevector path used to renormalize, the density matrix not).
        let kernel = DiagonalUnitary { diagonal: scaled };
        let sv = Statevector::new_uniform(1);
        let dm = sv.to_density_matrix();
        assert!(kernel.apply_sv(&sv).is_err());
        assert!(kernel.apply(&dm).is_err());
        let nan = DiagonalUnitary { diagonal: vec![C64::ONE, C64(f64::NAN, 0.0)] };
        assert!(nan.apply_sv(&sv).is_err());

        // Unit-modulus entries, to rounding, are accepted.
        let phase = C64::exp_i(0.3);
        let ok = DiagonalUnitary::new(vec![C64(1.0 + 1e-12, 0.0), phase]).unwrap();
        assert!(ok.apply_sv(&sv).is_ok());
        assert!(ok.apply(&dm).is_ok());
    }
}
