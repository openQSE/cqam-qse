//! The state-engine interface.
//!
//! A [`StateEngine`] holds quantum states (pure or mixed, wherever it keeps
//! them: host memory, a GPU) and performs every operation the simulator
//! needs on them. The simulator keeps everything else: handles, parameter
//! decoding, noise models, size limits and all randomness. Operations that
//! depend on chance take the uniform number the simulator drew, so a seed
//! gives the same draws whatever the engine.

use crate::prim::Prim;
use cqam_core::complex::C64;
use cqam_core::error::CqamError;
use cqam_core::instruction::DistId;
use cqam_core::register::DeviceDist;
use cqam_core::sampling::pick;
use std::ops::Range;

pub use cqam_core::quantum_backend::{Capabilities, Precision};

/// Quantum states and the operations on them.
///
/// Qubit 0 is the most significant bit of a basis index. Methods taking a
/// uniform draw `r` in [0, 1) use it exactly as documented, so that every
/// engine turns the same draws into the same outcomes (up to rounding of
/// the probabilities they compare against).
///
/// A copy of an engine is another handle on the same engine, for HFORK's
/// threads; it copies no state.
pub trait StateEngine: Clone + Send + Sync {
    /// A state held by the engine.
    type State: Send + Sync;

    /// Precision and size limits.
    fn capabilities(&self) -> Capabilities;

    /// Wait until all submitted work has finished. Default: none is queued.
    fn flush(&self) -> Result<(), CqamError> {
        Ok(())
    }

    // --- Creation ---------------------------------------------------------

    /// A register of `num_qubits` qubits in the distribution `dist`
    /// (`Bell` has two qubits whatever `num_qubits` says), pure or mixed.
    fn prepare(&self, dist: DistId, num_qubits: u8, mixed: bool) -> Result<Self::State, CqamError>;

    /// The pure state with these amplitudes (a power-of-two count, of
    /// norm 1).
    fn prepare_amplitudes(&self, amplitudes: Vec<C64>) -> Result<Self::State, CqamError>;

    /// The mixed state sum_i p_i |psi_i><psi_i| of an ensemble of pure
    /// states of one size.
    fn prepare_mixture(&self, ensemble: &[(f64, &[C64])]) -> Result<Self::State, CqamError>;

    /// An independent copy.
    fn duplicate(&self, state: &Self::State) -> Result<Self::State, CqamError>;

    // --- Shape ------------------------------------------------------------

    fn num_qubits(&self, state: &Self::State) -> u8;

    /// Whether the state is held as a density matrix.
    fn is_mixed(&self, state: &Self::State) -> bool;

    /// Hold the state as a density matrix from now on (no-op if it is).
    fn promote(&self, state: &mut Self::State) -> Result<(), CqamError>;

    // --- Evolution --------------------------------------------------------

    /// Apply the primitives in order. All are checked first: on error the
    /// state is unchanged. Channels need a mixed state.
    fn apply(&self, state: &mut Self::State, prims: &[Prim]) -> Result<(), CqamError>;

    /// Sample one branch of a one- or two-qubit channel ([`Prim::Channel`])
    /// on a pure state: with p_k the squared norm of K_k |psi>, branch k is
    /// the first whose running sum p_0 + ... + p_k exceeds `r` (the last
    /// branch of non-zero weight if none does). Applies K_k and
    /// renormalises, and returns whether K_k is a quantum jump
    /// ([`is_jump`](crate::prim::is_jump)). A mixed state is an error:
    /// apply the channel instead.
    fn sample_channel(
        &self,
        state: &mut Self::State,
        channel: &Prim,
        r: f64,
    ) -> Result<bool, CqamError>;

    /// Measure `qubit`: outcome 0 when `r` < P(qubit = 0), else 1. The state
    /// is projected onto the outcome and renormalised.
    fn measure(&self, state: &mut Self::State, qubit: u8, r: f64) -> Result<u8, CqamError>;

    /// The tensor product a (x) b, `a`'s qubits first. Mixed if either is.
    fn tensor(&self, a: &Self::State, b: &Self::State) -> Result<Self::State, CqamError>;

    /// The reduced (mixed) state of the first `keep` qubits.
    fn partial_trace(&self, state: &Self::State, keep: u8) -> Result<Self::State, CqamError>;

    // --- Reads --------------------------------------------------------------

    /// P(k) for the basis states k in `range`.
    fn probabilities(
        &self,
        state: &Self::State,
        range: Range<usize>,
    ) -> Result<Vec<f64>, CqamError>;

    /// A basis state drawn with the uniform number `r` in \[0, 1): the
    /// first k with r < P(0) + ... + P(k), summed left to right, or the
    /// last basis state if there is none.
    ///
    /// The default reads every probability. An engine may search blocks of
    /// them instead, comparing r against probabilities normalised by their
    /// sum, so its outcome can differ from the default's only when r falls
    /// within rounding of a boundary.
    fn sample(&self, state: &Self::State, r: f64) -> Result<u64, CqamError> {
        let dim = 1usize << self.num_qubits(state);
        let probs = self.probabilities(state, 0..dim)?;
        Ok(pick(probs, r).unwrap_or(dim - 1) as u64)
    }

    /// Whether [`StateEngine::keep_distribution`] leaves distributions on
    /// the device. The default is false: the caller reads them back.
    fn keeps_distributions(&self) -> bool {
        false
    }

    /// The distribution over the basis states of `state`, left where the
    /// state is (QOBSERVE in dist mode, without readout error). Only called
    /// when [`StateEngine::keeps_distributions`] is true.
    fn keep_distribution(&self, state: Self::State) -> Result<DeviceDist, CqamError> {
        let _ = state;
        Err(CqamError::TypeMismatch {
            instruction: "QOBSERVE".to_string(),
            detail: "this engine reads distributions back".to_string(),
        })
    }

    /// Amplitudes of the basis states in `range`; sqrt(P(k)) for a mixed
    /// state.
    fn amplitudes(&self, state: &Self::State, range: Range<usize>) -> Result<Vec<C64>, CqamError>;

    /// The density-matrix elements `rho[row][c]` for `c` in `cols`.
    fn row(
        &self,
        state: &Self::State,
        row: usize,
        cols: Range<usize>,
    ) -> Result<Vec<C64>, CqamError>;

    /// Tr(rho^2).
    fn purity(&self, state: &Self::State) -> f64;
}
