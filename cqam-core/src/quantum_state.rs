//! The common interface of the simulator's quantum states.

/// What every simulated quantum state answers: its size, its Born-rule
/// probabilities and its purity.
///
/// # Implementors
///
/// - `cqam_sim::statevector::Statevector` (pure states)
/// - `cqam_sim::density_matrix::DensityMatrix` (mixed states)
/// - `cqam_sim::quantum_register::QuantumRegister`, which holds either
pub trait QuantumState: std::fmt::Debug + Clone {
    /// Number of qubits this state represents.
    fn num_qubits(&self) -> u8;

    /// Hilbert space dimension: 2^num_qubits.
    fn dimension(&self) -> usize;

    /// Return the diagonal measurement probabilities.
    ///
    /// The k-th entry is the Born-rule probability of measuring basis state |k>.
    /// The returned Vec has length `self.dimension()`.
    fn diagonal_probabilities(&self) -> Vec<f64>;

    /// Purity metric: Tr(rho^2) for density matrices, 1.0 for pure states.
    ///
    /// Range: [1/dim, 1.0] where dim = 2^num_qubits.
    /// - 1.0 means pure state.
    /// - 1/dim means maximally mixed.
    fn purity(&self) -> f64;
}
