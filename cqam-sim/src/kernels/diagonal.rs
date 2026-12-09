//! Diagonal unitary kernel (kernel_id = 9).
//!
//! Applies an arbitrary diagonal unitary matrix whose entries are provided
//! as a vector of complex numbers read from CMEM. Each entry d_k multiplies
//! basis state |k>: the statevector transform is `psi'[k] = d_k * psi[k]`,
//! and the density matrix transform is `rho'[i][j] = d_i * rho[i][j] * conj(d_j)`.
//!
//! Unlike Rotate and PhaseShift, which compute diagonal entries from a
//! formula, this kernel reads entries from CMEM, allowing fully arbitrary
//! diagonal unitaries. With a range, the diagonal acts on some of the
//! register's qubits, and the others are untouched.

use std::borrow::Cow;

use crate::complex::C64;
use crate::density_matrix::DensityMatrix;
use crate::kernel::{Kernel, table_shift};
use crate::par;
use crate::statevector::Statevector;
use cqam_core::error::CqamError;
use cqam_core::kernel_spec::check_unit_modulus;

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
    /// The first qubit the diagonal acts on, the most significant of its
    /// k qubits.
    pub first: u8,
    /// The diagonal entries d_0, d_1, ..., d_{2^k - 1}, for the k qubits
    /// from `first`; 2^k entries, k >= 1, every qubit within the register.
    /// Each entry must have unit modulus (within
    /// [`UNIT_MODULUS_TOLERANCE`]) for the matrix to be unitary; the kernel
    /// refuses to apply otherwise.
    pub diagonal: Vec<C64>,
}

pub use cqam_core::kernel_spec::UNIT_MODULUS_TOLERANCE;

impl DiagonalUnitary {
    /// Build the kernel, failing unless every entry has unit modulus. A
    /// non-unitary diagonal would make the two paths disagree: the
    /// statevector result is renormalized, the density matrix is not.
    pub fn new(diagonal: Vec<C64>) -> Result<Self, CqamError> {
        Self::on_range(0, diagonal)
    }

    /// The kernel for the qubits from `first`, as many as the diagonal has
    /// entries for.
    pub fn on_range(first: u8, diagonal: Vec<C64>) -> Result<Self, CqamError> {
        let kernel = Self { first, diagonal };
        kernel.check_unit_modulus()?;
        Ok(kernel)
    }

    /// The diagonal on the whole register of `num_qubits` qubits.
    fn full(&self, num_qubits: u8) -> Result<Cow<'_, [C64]>, CqamError> {
        let shift = table_shift(INSTR, self.first, self.diagonal.len(), num_qubits)?;
        if shift == 0 && self.first == 0 {
            return Ok(Cow::Borrowed(&self.diagonal));
        }
        let mask = self.diagonal.len() - 1;
        Ok(Cow::Owned(par::map(1usize << num_qubits, |s| self.diagonal[s >> shift & mask])))
    }

    /// The fields are public, so `apply` checks again.
    fn check_unit_modulus(&self) -> Result<(), CqamError> {
        check_unit_modulus(INSTR, &self.diagonal)
    }
}

const INSTR: &str = "QKERNEL/DIAGONAL_UNITARY";

impl Kernel for DiagonalUnitary {
    fn apply(&self, input: &DensityMatrix) -> Result<DensityMatrix, CqamError> {
        let diagonal = self.full(input.num_qubits())?;
        self.check_unit_modulus()?;
        let mut result = input.clone();
        result.apply_diagonal_unitary(&diagonal);
        Ok(result)
    }

    fn supports_statevector(&self) -> bool {
        true
    }

    fn apply_sv(&self, input: &Statevector) -> Result<Statevector, CqamError> {
        let diagonal = self.full(input.num_qubits())?;
        self.check_unit_modulus()?;
        let amps = input.amplitudes();
        let result = par::map(input.dimension(), |k| diagonal[k] * amps[k]);
        Ok(Statevector::from_amplitudes(result).expect("the diagonal has unit-modulus entries"))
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
        let kernel = DiagonalUnitary { first: 0, diagonal: scaled };
        let sv = Statevector::new_uniform(1);
        let dm = sv.to_density_matrix();
        assert!(kernel.apply_sv(&sv).is_err());
        assert!(kernel.apply(&dm).is_err());
        let nan = DiagonalUnitary { first: 0, diagonal: vec![C64::ONE, C64(f64::NAN, 0.0)] };
        assert!(nan.apply_sv(&sv).is_err());

        // Unit-modulus entries, to rounding, are accepted.
        let phase = C64::exp_i(0.3);
        let ok = DiagonalUnitary::new(vec![C64(1.0 + 1e-12, 0.0), phase]).unwrap();
        assert!(ok.apply_sv(&sv).is_ok());
        assert!(ok.apply(&dm).is_ok());
    }
}
