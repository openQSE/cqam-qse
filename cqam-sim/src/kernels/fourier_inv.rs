//! Inverse Quantum Fourier Transform (IQFT) kernel: the QFT circuit of
//! [`super::fourier`] run backwards.

use crate::density_matrix::DensityMatrix;
use crate::kernel::Kernel;
use crate::kernels::fourier::{apply_mixed, apply_pure};
use crate::statevector::Statevector;
use cqam_core::error::CqamError;

/// Inverse Quantum Fourier Transform kernel (kernel_id = 7).
///
/// Constructs the IQFT unitary (conjugate transpose of QFT):
///   `IQFT[j][k] = (1/sqrt(N)) * exp(-2*pi*i*j*k/N)`
pub struct FourierInv;

impl Kernel for FourierInv {
    fn apply(&self, input: &DensityMatrix) -> Result<DensityMatrix, CqamError> {
        Ok(apply_mixed(input, 0..input.num_qubits(), true))
    }

    fn supports_statevector(&self) -> bool {
        true
    }

    fn apply_sv(&self, input: &Statevector) -> Result<Statevector, CqamError> {
        Ok(apply_pure(input, 0..input.num_qubits(), true))
    }
}
