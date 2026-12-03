//! QPU backend infrastructure for CQAM.
//!
//! This crate owns the `QpuBackend` trait, shared QPU infrastructure
//! (`ConnectivityGraph`, `CalibrationData`, `QpuMetrics`, `ConvergenceCriterion`,
//! `RawResults`), and the `MockQpuBackend` (behind the `mock` feature flag).
//!
//! Provider-specific backends (e.g., `cqam-qpu-ibm`) implement `QpuBackend`
//! and live in separate crates.

pub mod estimator;
pub mod traits;

#[cfg(feature = "mock")]
pub mod mock;

pub use traits::{
    CalibrationData, CircuitQuantumBackend, ConnectivityGraph, ConvergenceCriterion, QpuBackend,
    QpuError, QpuMetrics, RawResults,
};

pub use estimator::BayesianEstimator;
