//! State engines for CQAM.
//!
//! An engine holds quantum states and applies a small set of primitive
//! operations to them ([`prim::Prim`]): a k-qubit matrix, a diagonal, sparse
//! phases, a permutation, the Grover reflection, the Fourier transform and a
//! Kraus channel, each optionally controlled. Kernels and gates lower to
//! these, so an engine for new hardware implements six operations, not
//! eleven kernels.
//!
//! [`cpu`] applies them in place in f64, to amplitude vectors and to density
//! matrices alike (a density matrix being a vector over twice the qubits).

pub mod cpu;
pub mod prim;
