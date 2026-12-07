//! QPU backend infrastructure for CQAM.
//!
//! This crate owns the `QpuBackend` trait, shared QPU infrastructure
//! (`ConnectivityGraph`, `CalibrationData`, `QpuMetrics`, `ConvergenceCriterion`,
//! `RawResults`), and the `MockQpuBackend` (behind the `mock` feature flag).
//!
//! Provider-specific backends (e.g., `cqam-qpu-ibm`) implement `QpuBackend`
//! and live in separate crates.

pub mod adaptive;
pub mod estimator;
pub mod traits;

#[cfg(feature = "mock")]
pub mod mock;

pub use traits::{
    CalibrationData, CircuitQuantumBackend, ConnectivityGraph, ConvergenceCriterion, QpuBackend,
    QpuError, QpuMetrics, RawResults,
};

pub use estimator::BayesianEstimator;

/// An error's message followed by those of its sources, each after ": ",
/// for a report that keeps only a string. A failed HTTP request says why
/// only in its sources: reqwest's "error sending request for url (...)"
/// has "tcp connect error: Connection refused" below it.
pub fn error_chain(error: &dyn std::error::Error) -> String {
    let mut message = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        message.push_str(": ");
        message.push_str(&cause.to_string());
        source = cause.source();
    }
    message
}

#[cfg(test)]
mod tests {
    use std::fmt;

    #[derive(Debug)]
    struct Layer(&'static str, Option<Box<Layer>>);

    impl fmt::Display for Layer {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(self.0)
        }
    }

    impl std::error::Error for Layer {
        fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
            self.1.as_deref().map(|e| e as _)
        }
    }

    #[test]
    fn test_error_chain_lists_every_source() {
        let inner = Layer("refused", None);
        assert_eq!(super::error_chain(&inner), "refused");
        let outer = Layer("sending", Some(Box::new(Layer("connect", Some(Box::new(inner))))));
        assert_eq!(super::error_chain(&outer), "sending: connect: refused");
    }
}
