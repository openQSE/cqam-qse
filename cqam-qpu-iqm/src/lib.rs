//! IQM Radiance backend for CQAM, using the IQM Server circuit API.
//!
//! The server URL, quantum-computer alias, and bearer token are supplied by
//! the caller. Device qubits and calibrated CZ loci are discovered at startup.

mod backend;
mod circuit;
mod error;
mod rest;

pub use backend::IqmQpuBackend;
pub use error::IqmError;
