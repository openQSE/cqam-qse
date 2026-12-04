//! State engines for CQAM.
//!
//! An engine holds quantum states and applies a small set of primitive
//! operations to them ([`prim::Prim`]): a k-qubit matrix, a diagonal, sparse
//! phases, a permutation, the Grover reflection, the Fourier transform and a
//! Kraus channel, each optionally controlled. Kernels and gates lower to
//! these, so an engine for new hardware implements six operations, not
//! eleven kernels.
//!
//! [`lower::lower`] turns a decoded kernel into primitives, with the
//! simulator's semantics. [`cpu`] applies them in place in f64, to amplitude
//! vectors and to density matrices alike (a density matrix being a vector
//! over twice the qubits). [`engine::StateEngine`] is the interface a
//! simulator drives an engine through.

pub mod cpu;
pub mod engine;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod lower;
pub mod prim;
