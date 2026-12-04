//! Error types for the cqam-micro compilation pipeline.

use cqam_core::error::CqamError;
use std::fmt;

/// Errors that can occur during micro-compilation (decomposition, routing,
/// native mapping, optimization, or caching).
#[derive(Debug)]
pub enum MicroError {
    /// A kernel could not be decomposed into the standard gate set.
    DecompositionFailed { kernel: String, detail: String },

    /// Routing could not place a two-qubit gate on adjacent physical qubits
    /// within the allowed SWAP budget.
    RoutingFailed { detail: String },

    /// A gate type has no mapping in the target native gate set.
    UnsupportedGate { gate: String },

    /// The program needs more qubits than the device has.
    TooManyQubits { required: u32, available: u32 },

    /// Wire index references a qubit outside the program's wire count.
    InvalidWire { wire: u32, num_wires: u32 },

    /// A parameter required for decomposition was symbolic (unresolved).
    UnresolvedParam { context: String },

    /// Circuit cache error.
    CacheError { detail: String },

    /// The kernel's parameters are invalid
    /// ([`cqam_core::kernel_spec::KernelSpec::decode`] refused them). Converts
    /// back to the same error the simulator reports.
    InvalidParams(CqamError),

    /// A compiler pass changed what the circuit computes: the state its
    /// output leaves |0...0> in has overlap `overlap` (not 1) with its
    /// input's. Found by the check [`crate::pass::PassManager::verify`]
    /// turns on.
    PassChangedCircuit { pass: String, overlap: f64 },
}

impl fmt::Display for MicroError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MicroError::DecompositionFailed { kernel, detail } => {
                write!(f, "decomposition of kernel {} failed: {}", kernel, detail)
            }
            MicroError::RoutingFailed { detail } => write!(f, "routing failed: {}", detail),
            MicroError::UnsupportedGate { gate } => {
                write!(f, "unsupported gate in target native set: {}", gate)
            }
            MicroError::TooManyQubits { required, available } => {
                write!(f, "program uses {} qubits but the device has {}", required, available)
            }
            MicroError::InvalidWire { wire, num_wires } => {
                write!(f, "wire {} out of range (num_wires={})", wire, num_wires)
            }
            MicroError::UnresolvedParam { context } => {
                write!(f, "unresolved symbolic parameter in {}", context)
            }
            MicroError::CacheError { detail } => write!(f, "circuit cache error: {}", detail),
            MicroError::InvalidParams(err) => write!(f, "{}", err),
            MicroError::PassChangedCircuit { pass, overlap } => write!(
                f,
                "compiler pass {} changed what the circuit computes (overlap {:.12})",
                pass, overlap
            ),
        }
    }
}

impl std::error::Error for MicroError {}

impl From<MicroError> for CqamError {
    fn from(err: MicroError) -> Self {
        let err = match err {
            MicroError::TooManyQubits { required, available } => {
                return CqamError::QpuQubitAllocationFailed { required, available };
            }
            MicroError::InvalidParams(err) => return err,
            other => other,
        };
        let operation = match &err {
            MicroError::DecompositionFailed { kernel, .. } => format!("decompose/{}", kernel),
            MicroError::RoutingFailed { .. } => "routing".to_string(),
            MicroError::UnsupportedGate { gate } => format!("native_map/{}", gate),
            MicroError::TooManyQubits { .. } => "allocation".to_string(),
            MicroError::InvalidWire { .. } => "wire_validation".to_string(),
            MicroError::UnresolvedParam { .. } => "param_resolution".to_string(),
            MicroError::CacheError { .. } => "cache".to_string(),
            MicroError::PassChangedCircuit { pass, .. } => format!("verify/{}", pass),
            MicroError::InvalidParams(_) => unreachable!("returned above"),
        };
        CqamError::QpuUnsupportedOperation { operation, detail: format!("{}", err) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_micro_error_display() {
        let e = MicroError::DecompositionFailed {
            kernel: "Fourier".to_string(),
            detail: "too many qubits".to_string(),
        };
        let s = format!("{}", e);
        assert!(s.contains("Fourier"));
        assert!(s.contains("too many qubits"));

        let e2 = MicroError::RoutingFailed { detail: "no path".to_string() };
        assert!(format!("{}", e2).contains("no path"));

        let e3 = MicroError::UnsupportedGate { gate: "CustomUnitary".to_string() };
        assert!(format!("{}", e3).contains("CustomUnitary"));

        let e4 = MicroError::InvalidWire { wire: 5, num_wires: 3 };
        assert!(format!("{}", e4).contains("5"));

        let e5 = MicroError::UnresolvedParam { context: "Rotate".to_string() };
        assert!(format!("{}", e5).contains("Rotate"));

        let e6 = MicroError::CacheError { detail: "mismatch".to_string() };
        assert!(format!("{}", e6).contains("mismatch"));
    }

    #[test]
    fn test_micro_error_into_cqam_error() {
        let e = MicroError::DecompositionFailed {
            kernel: "Fourier".to_string(),
            detail: "test".to_string(),
        };
        let ce: CqamError = e.into();
        let s = format!("{}", ce);
        assert!(s.contains("Fourier"));

        let e2 = MicroError::RoutingFailed { detail: "test".to_string() };
        let ce2: CqamError = e2.into();
        let s2 = format!("{}", ce2);
        assert!(s2.contains("routing"));

        let e3 = MicroError::PassChangedCircuit { pass: "peephole".to_string(), overlap: 0.5 };
        let ce3: CqamError = e3.into();
        assert!(matches!(
            &ce3,
            CqamError::QpuUnsupportedOperation { operation, detail }
                if operation == "verify/peephole" && detail.contains("overlap 0.5")
        ));
    }
}
