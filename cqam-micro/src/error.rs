//! Error types for the cqam-micro compilation pipeline.

use cqam_core::error::CqamError;
use cqam_core::instruction::KernelId;
use std::fmt;

/// Errors that can occur during micro-compilation (decomposition, routing,
/// native mapping, optimization, or caching).
#[derive(Debug)]
pub enum MicroError {
    /// A kernel could not be decomposed into the standard gate set.
    DecompositionFailed { kernel: KernelId, detail: String },

    /// A two-qubit gate could not be put on coupled qubits: the device's
    /// graph has no path between them, or the passes did not route.
    RoutingFailed { detail: String },

    /// A gate type has no mapping in the target native gate set.
    UnsupportedGate { gate: String },

    /// The program needs more qubits than the device has.
    TooManyQubits { required: u32, available: u32 },

    /// A parameter required for decomposition was symbolic (unresolved).
    UnresolvedParam { context: String },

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
            MicroError::UnresolvedParam { context } => {
                write!(f, "unresolved symbolic parameter in {}", context)
            }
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
    /// Too many qubits is a failed allocation; invalid kernel parameters are
    /// the error the simulator reports for them; a symbolic parameter left
    /// unresolved is a type mismatch, as `Gate1q::try_matrix` reports it.
    /// Everything else is an operation the QPU path cannot carry out.
    fn from(err: MicroError) -> Self {
        let err = match err {
            MicroError::TooManyQubits { required, available } => {
                return CqamError::QpuQubitAllocationFailed { required, available };
            }
            MicroError::InvalidParams(err) => return err,
            MicroError::UnresolvedParam { context } => {
                return CqamError::TypeMismatch {
                    instruction: context,
                    detail: "unresolved symbolic parameter".to_string(),
                };
            }
            other => other,
        };
        let operation = match &err {
            MicroError::DecompositionFailed { kernel, .. } => format!("decompose/{}", kernel),
            MicroError::RoutingFailed { .. } => "routing".to_string(),
            MicroError::UnsupportedGate { gate } => format!("native_map/{}", gate),
            MicroError::TooManyQubits { .. }
            | MicroError::UnresolvedParam { .. }
            | MicroError::InvalidParams(_) => {
                unreachable!("returned above")
            }
            MicroError::PassChangedCircuit { pass, .. } => format!("verify/{}", pass),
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
            kernel: KernelId::Fourier,
            detail: "too many qubits".to_string(),
        };
        let s = format!("{}", e);
        assert!(s.contains("fourier"));
        assert!(s.contains("too many qubits"));

        let e2 = MicroError::RoutingFailed { detail: "no path".to_string() };
        assert!(format!("{}", e2).contains("no path"));

        let e3 = MicroError::UnsupportedGate { gate: "CustomUnitary".to_string() };
        assert!(format!("{}", e3).contains("CustomUnitary"));

        let e5 = MicroError::UnresolvedParam { context: "Rotate".to_string() };
        assert!(format!("{}", e5).contains("Rotate"));
    }

    #[test]
    fn test_micro_error_into_cqam_error() {
        let e = MicroError::DecompositionFailed {
            kernel: KernelId::Fourier,
            detail: "test".to_string(),
        };
        let ce: CqamError = e.into();
        assert!(matches!(
            &ce,
            CqamError::QpuUnsupportedOperation { operation, .. } if operation == "decompose/fourier"
        ));

        let e2 = MicroError::RoutingFailed { detail: "test".to_string() };
        let ce2: CqamError = e2.into();
        let s2 = format!("{}", ce2);
        assert!(s2.contains("routing"));

        // An unresolved parameter is a type mismatch, as in cqam-core.
        let ce: CqamError = MicroError::UnresolvedParam { context: "Rx".to_string() }.into();
        assert!(matches!(
            &ce,
            CqamError::TypeMismatch { instruction, detail }
                if instruction == "Rx" && detail.contains("unresolved")
        ));
        let ce: CqamError = MicroError::TooManyQubits { required: 9, available: 5 }.into();
        assert!(matches!(ce, CqamError::QpuQubitAllocationFailed { required: 9, available: 5 }));

        let e3 = MicroError::PassChangedCircuit { pass: "peephole".to_string(), overlap: 0.5 };
        let ce3: CqamError = e3.into();
        assert!(matches!(
            &ce3,
            CqamError::QpuUnsupportedOperation { operation, detail }
                if operation == "verify/peephole" && detail.contains("overlap 0.5")
        ));
    }
}
