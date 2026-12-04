//! Phase shift kernel (kernel_id = 6).
//!
//! Constructs a diagonal unitary where the phase ramp rate is determined
//! by the modulus of a complex parameter: `U[k][k] = exp(i * |z| * k)`.
//!
//! It is [`Rotate`] with the angle |z| = sqrt(re^2 + im^2), and applies
//! one: z = (theta, 0.0) gives Rotate { theta }. It preserves diagonal
//! probabilities.

use crate::complex::C64;
use crate::density_matrix::DensityMatrix;
use crate::kernel::Kernel;
use crate::kernels::rotate::Rotate;
use crate::statevector::Statevector;
use cqam_core::error::CqamError;

/// Phase shift kernel parameterized by a complex amplitude.
///
/// Constructed by the QKERNELZ executor with `amplitude = Z[zctx0]`.
/// The effective rotation angle is the modulus |amplitude|.
pub struct PhaseShift {
    /// Complex amplitude from the Z-file. The kernel uses |amplitude|
    /// as the phase ramp rate per basis state.
    pub amplitude: C64,
}

impl PhaseShift {
    /// The [`Rotate`] by the angle |amplitude|, which this kernel is.
    fn rotation(&self) -> Rotate {
        Rotate { theta: self.amplitude.norm() }
    }
}

impl Kernel for PhaseShift {
    fn apply(&self, input: &DensityMatrix) -> Result<DensityMatrix, CqamError> {
        self.rotation().apply(input)
    }

    fn supports_statevector(&self) -> bool {
        true
    }

    fn apply_sv(&self, input: &Statevector) -> Result<Statevector, CqamError> {
        self.rotation().apply_sv(input)
    }
}
