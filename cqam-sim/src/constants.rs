//! Centralized constants for the cqam-sim simulation crate.

/// Minimum collection size to use parallel (Rayon) iteration.
/// Below this threshold, sequential iteration is faster due to thread-pool overhead.
pub const PAR_THRESHOLD: usize = 256;

/// Tolerance for entanglement detection via single-qubit reduced purity.
/// If any qubit's reduced purity falls below `1.0 - EF_EPSILON`, the state
/// is considered entangled.
pub const EF_EPSILON: f64 = 1e-10;

/// Tolerance for superposition detection: amplitudes (or diagonal elements)
/// with probability below this threshold are treated as zero.
pub const SF_EPSILON: f64 = 1e-12;

/// Maximum number of qubits supported by the full density-matrix backend.
pub const MAX_QUBITS: u8 = 16;

/// Maximum number of qubits supported by the statevector backend.
pub const MAX_SV_QUBITS: u8 = 24;

/// Default memory limit for one density matrix: 8 GiB, which allows up to
/// 14 qubits (4 GiB). A 15-qubit matrix needs 16 GiB and a 16-qubit one 64 GiB.
pub const DEFAULT_DENSITY_MATRIX_LIMIT: u64 = 8 << 30;
