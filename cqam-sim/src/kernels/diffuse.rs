//! Grover's diffusion operator kernel (amplitude amplification step).

use crate::complex::C64;
use crate::density_matrix::DensityMatrix;
use crate::kernel::Kernel;
use crate::par;
use crate::statevector::Statevector;
use cqam_core::error::CqamError;

/// Grover's diffusion kernel (kernel_id = 3).
///
/// D = 2|s><s| - I, where |s> = (1/sqrt(N)) sum_k |k>.
/// Matrix entries: `D[j][k] = 2/N - delta_{j,k}`
pub struct Diffuse;

impl Kernel for Diffuse {
    fn apply(&self, input: &DensityMatrix) -> Result<DensityMatrix, CqamError> {
        let dim = input.dimension();
        let n_f64 = dim as f64;

        let mut unitary = vec![C64::ZERO; dim * dim];
        for j in 0..dim {
            for k in 0..dim {
                let val = 2.0 / n_f64 - if j == k { 1.0 } else { 0.0 };
                unitary[j * dim + k] = C64(val, 0.0);
            }
        }

        let mut result = input.clone();
        result.apply_unitary(&unitary);
        Ok(result)
    }

    fn supports_statevector(&self) -> bool {
        true
    }

    fn apply_sv(&self, input: &Statevector) -> Result<Statevector, CqamError> {
        // D|psi> = 2|s><s|psi> - |psi>, so D|psi>_j = 2 * mean - psi_j,
        // the mean of the amplitudes.
        let amps = input.amplitudes();
        let dim = amps.len();
        let mean = par::ordered_sum(dim, C64::ZERO, |k| amps[k]).scale(1.0 / dim as f64);
        let two_mean = mean.scale(2.0);
        let result = par::map(dim, |j| two_mean - amps[j]);
        Ok(Statevector::from_amplitudes(result).expect("the diffusion is unitary"))
    }
}
