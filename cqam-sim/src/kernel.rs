//! Quantum kernel trait for unitary density-matrix transformations.
//!
//! Each `Kernel` implementation constructs its unitary matrix U and applies
//! the transformation rho' = U rho U†. Kernels operate on the full register;
//! partial (qubit-selective) application is not currently supported.

use crate::complex::C64;
use crate::density_matrix::DensityMatrix;
use crate::statevector::Statevector;
use cqam_core::error::CqamError;
use cqam_core::kernel_spec::KernelSpec;

/// A quantum kernel that transforms a density matrix via unitary evolution.
///
/// Each kernel constructs its unitary matrix U and applies rho' = U rho U^dagger.
/// Kernels operate on the full register (all qubits); partial application is not
/// supported (no qubit-level addressing within a register).
pub trait Kernel {
    /// Apply this kernel's unitary transformation to the input density matrix.
    ///
    /// # Errors
    ///
    /// Returns `Err(CqamError::TypeMismatch)` if the kernel parameters are
    /// incompatible with the input state (e.g., Grover target >= dimension,
    /// Entangle on a 1-qubit register).
    fn apply(&self, input: &DensityMatrix) -> Result<DensityMatrix, CqamError>;

    /// Whether this kernel implements [`Kernel::apply_sv`].
    ///
    /// A pure register is promoted to a density matrix only for kernels that
    /// return `false`; an error from `apply_sv` is never a reason to promote.
    /// Kernels that override `apply_sv` must also return `true` here.
    fn supports_statevector(&self) -> bool {
        false
    }

    /// Apply to a statevector (pure-state fast path).
    ///
    /// Default implementation returns an error indicating the kernel does not
    /// support statevector mode. Kernels that can operate on pure states
    /// should override this (and [`Kernel::supports_statevector`]).
    fn apply_sv(&self, _input: &Statevector) -> Result<Statevector, CqamError> {
        Err(CqamError::TypeMismatch {
            instruction: "Kernel::apply_sv".to_string(),
            detail: "kernel does not support statevector mode".to_string(),
        })
    }
}

/// Where a table of `len` entries for the k qubits from `first` (2^k =
/// `len`, k >= 1) sits in a register of `num_qubits` qubits: the bit
/// position of its least significant qubit, `num_qubits - first - k`.
pub(crate) fn table_shift(
    instruction: &str,
    first: u8,
    len: usize,
    num_qubits: u8,
) -> Result<u32, CqamError> {
    let count = len.trailing_zeros();
    let end = u32::from(first) + count;
    if !len.is_power_of_two() || count == 0 || end > u32::from(num_qubits) {
        return Err(CqamError::TypeMismatch {
            instruction: instruction.to_string(),
            detail: format!(
                "a table of {} entries from qubit {} does not fit a {}-qubit register",
                len, first, num_qubits
            ),
        });
    }
    Ok(u32::from(num_qubits) - end)
}

/// The simulator kernel for a decoded kernel invocation.
///
/// # Errors
///
/// Fails if the kernel refuses the decoded parameters.
pub fn from_spec(spec: &KernelSpec) -> Result<Box<dyn Kernel>, CqamError> {
    use crate::kernels::{
        controlled_u::ControlledU, diagonal::DiagonalUnitary, diffuse::Diffuse, entangle::Entangle,
        fourier::PartialFourier, grover::GroverIter, init::Init, permutation::Permutation,
        phase::PhaseShift, rotate::Rotate,
    };
    Ok(match spec {
        KernelSpec::Init => Box::new(Init),
        KernelSpec::Entangle => Box::new(Entangle),
        &KernelSpec::Fourier { first, count } => {
            Box::new(PartialFourier { first, count, inverse: false })
        }
        &KernelSpec::FourierInv { first, count } => {
            Box::new(PartialFourier { first, count, inverse: true })
        }
        KernelSpec::Diffuse => Box::new(Diffuse),
        KernelSpec::GroverIter { targets } => match targets.as_slice() {
            [target] => Box::new(GroverIter::single(*target)),
            _ => Box::new(GroverIter::multi(targets.clone())),
        },
        KernelSpec::Rotate { theta } => Box::new(Rotate { theta: *theta }),
        KernelSpec::PhaseShift { amplitude } => Box::new(PhaseShift { amplitude: *amplitude }),
        KernelSpec::DiagonalUnitary { first, diagonal } => {
            Box::new(DiagonalUnitary::on_range(*first, diagonal.clone())?)
        }
        KernelSpec::Permutation { first, table } => {
            Box::new(Permutation::on_range(*first, table.clone())?)
        }
        KernelSpec::ControlledU(cu) => {
            // ControlledU takes scalar sub-kernel parameters (and folds the
            // power into Rotate and PhaseShift); kernels with more data than
            // a scalar (a diagonal, a table, several Grover targets) are
            // passed pre-built.
            let (param, sub_kernel_override) = match cu.sub.as_ref() {
                KernelSpec::Rotate { theta } => (C64(*theta, 0.0), None),
                KernelSpec::PhaseShift { amplitude } => (*amplitude, None),
                sub @ (KernelSpec::GroverIter { .. }
                | KernelSpec::DiagonalUnitary { .. }
                | KernelSpec::Permutation { .. }) => (C64::ZERO, Some(from_spec(sub)?)),
                _ => (C64::ZERO, None),
            };
            Box::new(ControlledU {
                control_qubit: cu.control,
                sub_kernel_id: cu.sub.id(),
                power: cu.power,
                param_re: param.0,
                param_im: param.1,
                target_qubits: cu.target_qubits,
                sub_kernel_override,
            })
        }
    })
}
