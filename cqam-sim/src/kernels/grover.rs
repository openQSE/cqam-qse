//! Grover iteration kernel: one oracle phase-flip followed by diffusion.

use crate::complex::C64;
use crate::density_matrix::DensityMatrix;
use crate::kernel::Kernel;
use crate::kernels::diffuse::Diffuse;
use crate::statevector::Statevector;
use cqam_core::error::CqamError;

/// One Grover iteration kernel (kernel_id = 4).
///
/// G = D * O where:
/// - Oracle O: diagonal with -1 at each target state, +1 elsewhere
/// - Diffusion D: 2|s><s| - I
///
/// When `extra_targets` is empty, behaves as a standard single-target
/// Grover iteration. When `extra_targets` contains additional values,
/// applies the oracle phase flip to ALL marked states simultaneously.
pub struct GroverIter {
    /// All marked basis states, precomputed as a set for O(1) lookup.
    target_set: std::collections::HashSet<usize>,
    /// All marked basis states as a vec (for external access).
    targets: Vec<usize>,
}

impl GroverIter {
    /// Single-target constructor (backward compatible).
    pub fn single(target: usize) -> Self {
        let targets = vec![target];
        let target_set = targets.iter().copied().collect();
        GroverIter { target_set, targets }
    }

    /// Multi-target constructor.
    pub fn multi(targets: Vec<usize>) -> Self {
        assert!(!targets.is_empty(), "multi-target Grover requires at least one target");
        let target_set = targets.iter().copied().collect();
        GroverIter { target_set, targets }
    }

    /// Return all target states.
    pub fn all_targets(&self) -> &[usize] {
        &self.targets
    }
}

impl GroverIter {
    /// Refuse targets outside a register of dimension `dim`.
    fn check(&self, dim: usize) -> Result<(), CqamError> {
        match self.targets.iter().find(|&&t| t >= dim) {
            Some(t) => Err(CqamError::TypeMismatch {
                instruction: "QKERNEL/GROVER".to_string(),
                detail: format!("Grover target {} exceeds dimension {}", t, dim),
            }),
            None => Ok(()),
        }
    }
}

impl Kernel for GroverIter {
    /// G rho G^dagger: the oracle as a diagonal unitary, then [`Diffuse`].
    fn apply(&self, input: &DensityMatrix) -> Result<DensityMatrix, CqamError> {
        let dim = input.dimension();
        self.check(dim)?;
        let mut oracle = vec![C64::ONE; dim];
        for &t in &self.target_set {
            oracle[t] = -C64::ONE;
        }
        let mut marked = input.clone();
        marked.apply_diagonal_unitary(&oracle);
        Diffuse.apply(&marked)
    }

    fn supports_statevector(&self) -> bool {
        true
    }

    /// The oracle flips the sign of each target amplitude, then [`Diffuse`].
    fn apply_sv(&self, input: &Statevector) -> Result<Statevector, CqamError> {
        self.check(input.dimension())?;
        let mut amps = input.amplitudes().to_vec();
        for &t in &self.target_set {
            amps[t] = -amps[t];
        }
        Diffuse.apply_sv(&Statevector::from_amplitudes(amps).expect("the oracle is unitary"))
    }
}
