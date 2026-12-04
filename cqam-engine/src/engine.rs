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
use std::ops::Range;

/// The arithmetic an engine computes in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    /// IEEE single precision.
    F32,
    /// Double precision emulated with pairs of f32 ("double-single").
    Df64,
    /// IEEE double precision.
    F64,
}

impl Precision {
    /// A tolerance for comparing probabilities computed at this precision.
    pub fn tolerance(self) -> f64 {
        match self {
            Precision::F32 => 1e-4,
            Precision::Df64 => 1e-9,
            Precision::F64 => 1e-12,
        }
    }
}

/// What an engine can do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Capabilities {
    /// A short name for messages ("cpu", "wgpu: Apple M5").
    pub name: String,
    pub precision: Precision,
    /// Largest pure state, in qubits.
    pub max_pure_qubits: u8,
    /// Largest mixed state, in qubits.
    pub max_mixed_qubits: u8,
}

/// Quantum states and the operations on them.
///
/// Qubit 0 is the most significant bit of a basis index. Methods taking a
/// uniform draw `r` in [0, 1) use it exactly as documented, so that every
/// engine turns the same draws into the same outcomes (up to rounding of
/// the probabilities they compare against).
pub trait StateEngine: Send + Sync {
    /// A state held by the engine.
    type State: Send + Sync;

    /// Precision and size limits.
    fn capabilities(&self) -> Capabilities;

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
    /// renormalises. A mixed state is an error: apply the channel instead.
    fn sample_channel(
        &self,
        state: &mut Self::State,
        channel: &Prim,
        r: f64,
    ) -> Result<(), CqamError>;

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
