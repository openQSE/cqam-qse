//! Unified error type for all CQAM operations.
//!
//! All library functions return `Result<T, CqamError>` rather than panicking,
//! allowing callers to propagate or handle errors explicitly.

use std::fmt;

use crate::register::RegFile;

/// Unified error type for all CQAM operations.
///
/// Covers parsing, execution, I/O, and configuration errors.
/// All library functions return `Result<T, CqamError>` instead of panicking.
///
/// New variants may be added without a major version change, so a `match`
/// outside this crate needs a `_` arm.
/// Why postselection could not stand in for the feedback a use of a
/// mid-circuit outcome needs (see [`CqamError::OutcomeUnavailable`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoPostselection {
    /// The outcome has no postselection slot: the backend cannot
    /// postselect, or the run had used all 64 slots when it was measured.
    NoSlot,
    /// The outcome's circuit ran before a use fixed it.
    TooLate,
    /// The use is a store to shared memory, which is not postselected.
    SharedStore,
}

impl fmt::Display for NoPostselection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            NoPostselection::NoSlot => {
                "the outcome has no postselection slot (the run had used all 64, or the backend \
                 has none)"
            }
            NoPostselection::TooLate => "its circuit ran before a use fixed the outcome",
            NoPostselection::SharedStore => "a store to shared memory is not postselected",
        })
    }
}

#[derive(Debug)]
#[non_exhaustive]
pub enum CqamError {
    /// Type mismatch during instruction execution (e.g., wrong register file,
    /// wrong HybridValue variant for a reduction).
    TypeMismatch { instruction: String, detail: String },

    /// Unknown quantum kernel ID.
    UnknownKernel(String),

    /// Parse error with line number and message.
    ParseError { line: usize, message: String },

    /// I/O error (file read/write).
    IoError(std::io::Error),

    /// Configuration file error.
    ConfigError(String),

    /// Invalid opcode in binary program.
    InvalidOpcode(u8),

    /// Decode error at a specific PC.
    DecodeError { pc: usize, message: String },

    /// Division by zero.
    DivisionByZero { instruction: String },

    /// Register index out of bounds.
    RegisterOutOfBounds { file: RegFile, index: u8 },

    /// Attempted to read an uninitialized register (e.g., empty quantum register).
    UninitializedRegister { file: RegFile, index: u8 },

    /// A backend was given a quantum-state handle it does not hold (one never
    /// allocated, or already consumed). The VM only passes handles it got
    /// from the backend, so this is an internal error.
    UnknownHandle { handle: u64 },

    /// `qload` from a QMEM slot that holds no state.
    EmptyQMemSlot { addr: u8 },

    /// Label not found during assembly / encoding.
    UnresolvedLabel(String),

    /// Duplicate label definition during assembly.
    DuplicateLabel { name: String, first: u32, second: u32 },

    /// Address does not fit in the required bit width.
    AddressOverflow { label: String, address: u32, max_bits: u8 },

    /// Operand value out of range for its bit-field width.
    OperandOverflow { field: String, value: u32, max: u32 },

    /// `error`, raised by the source line `line` (1-based): how the
    /// assembler locates an error it finds after parsing, such as an
    /// unresolved label or an operand too wide for its field.
    AtLine { line: usize, error: Box<CqamError> },

    /// Invalid binary file (bad magic, truncated, etc.).
    InvalidBinary(String),

    /// Memory address out of range during register-indirect access.
    AddressOutOfRange { instruction: String, address: i64 },

    /// Qubit or state index out of range for a quantum register.
    QuantumIndexOutOfRange { instruction: String, index: usize, limit: usize },

    /// Qubit budget exceeded (e.g., tensor product would exceed MAX_SV_QUBITS).
    QubitLimitExceeded { instruction: String, required: u8, max: u8 },

    /// A density matrix would need more memory than the configured limit
    /// (`max_density_matrix_gib`). `bytes` and `limit` are in bytes.
    DensityMatrixTooLarge { instruction: String, qubits: u8, bytes: u64, limit: u64 },

    /// A thread reached the cycle limit (`max_cycles`).
    CycleLimitExceeded { thread_id: u16, pc: usize, limit: usize },

    /// Error during fork/merge thread operations.
    ///
    /// Covers nested HFORK, thread panic, thread join failure.
    ForkError(String),

    /// Write to .shared memory outside HATMS/HATME atomic section.
    SharedMemoryViolation { address: u32, thread_id: u16 },

    /// Quantum operation attempted inside HATMS/HATME atomic section.
    QuantumInAtomicSection { instruction: String },

    /// Invalid numeric ID for a typed domain (e.g., kernel, distribution, flag).
    InvalidId { domain: &'static str, value: u8 },

    /// Bell pair budget exhausted during teleportation-based QSTORE/QLOAD.
    BellPairExhausted { instruction: String },

    /// QPU job submission failed.
    QpuSubmissionFailed { provider: String, detail: String },
    /// QPU device offline or unavailable.
    QpuDeviceOffline { provider: String },
    /// Not enough physical qubits on the target device.
    QpuQubitAllocationFailed { required: u32, available: u32 },
    /// Operation not supported by the QPU backend.
    QpuUnsupportedOperation { operation: String, detail: String },
    /// An instruction used the outcome of a mid-circuit measurement that the
    /// backend cannot feed back while the circuit runs (a QPU without
    /// dynamic circuits), nor postselect, for `why`: `instruction` used the
    /// outcome measured at `cycle`.
    OutcomeUnavailable { instruction: String, cycle: usize, why: NoPostselection },
    /// `instruction` read DF while its value depended on a decoherence
    /// monitor (`monitor`, by name) that has no reading on this backend.
    MonitorUnavailable { instruction: String, monitor: String },
    /// QPU shot budget exhausted.
    QpuShotBudgetExhausted { budget: u32, used: u32 },
    /// QPU calibration data error.
    QpuCalibrationError { detail: String },
}

impl fmt::Display for CqamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CqamError::TypeMismatch { instruction, detail } => {
                write!(f, "Type mismatch in {}: {}", instruction, detail)
            }
            CqamError::UnknownKernel(name) => {
                write!(f, "Unknown kernel: {}", name)
            }
            CqamError::ParseError { line, message } => {
                write!(f, "Parse error at line {}: {}", line, message)
            }
            CqamError::IoError(err) => {
                write!(f, "I/O error: {}", err)
            }
            CqamError::ConfigError(msg) => {
                write!(f, "Configuration error: {}", msg)
            }
            CqamError::InvalidOpcode(op) => {
                write!(f, "Invalid opcode: 0x{:02X}", op)
            }
            CqamError::DecodeError { pc, message } => {
                write!(f, "Decode error at PC {}: {}", pc, message)
            }
            CqamError::DivisionByZero { instruction } => {
                write!(f, "Division by zero in {}", instruction)
            }
            CqamError::RegisterOutOfBounds { file, index } => {
                write!(f, "Register out of bounds: {}[{}]", file.prefix(), index)
            }
            CqamError::UninitializedRegister { file, index } => {
                write!(f, "Uninitialized register: {}[{}]", file.prefix(), index)
            }
            CqamError::UnknownHandle { handle } => {
                write!(f, "No quantum state for handle {}", handle)
            }
            CqamError::EmptyQMemSlot { addr } => {
                write!(f, "Empty QMEM slot: QMEM[{}]", addr)
            }
            CqamError::UnresolvedLabel(name) => {
                write!(f, "Unresolved label: {}", name)
            }
            CqamError::DuplicateLabel { name, first, second } => {
                write!(f, "Duplicate label '{}': first at {}, second at {}", name, first, second)
            }
            CqamError::AddressOverflow { label, address, max_bits } => {
                write!(
                    f,
                    "Address overflow for '{}': address {} exceeds {}-bit limit",
                    label, address, max_bits
                )
            }
            CqamError::OperandOverflow { field, value, max } => {
                write!(f, "Operand overflow: {} = {} exceeds max {}", field, value, max)
            }
            CqamError::AtLine { line, error } => write!(f, "line {}: {}", line, error),
            CqamError::InvalidBinary(msg) => {
                write!(f, "Invalid binary: {}", msg)
            }
            CqamError::AddressOutOfRange { instruction, address } => {
                write!(
                    f,
                    "Address out of range in {}: {} is not a valid CMEM address (0..{})",
                    instruction,
                    address,
                    crate::constants::CMEM_SIZE - 1
                )
            }
            CqamError::QuantumIndexOutOfRange { instruction, index, limit } => {
                write!(
                    f,
                    "Index out of range in {}: {} exceeds register dimension {}",
                    instruction, index, limit
                )
            }
            CqamError::QubitLimitExceeded { instruction, required, max } => {
                write!(
                    f,
                    "Qubit limit exceeded in {}: requires {} qubits, maximum is {}",
                    instruction, required, max
                )
            }
            CqamError::DensityMatrixTooLarge { instruction, qubits, bytes, limit } => {
                let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
                write!(
                    f,
                    "{}: a {}-qubit density matrix needs {:.1} GiB, over the {:.1} GiB limit \
                     (max_density_matrix_gib). Use the trajectory noise method, the \
                     statevector backend, fewer qubits, or raise the limit",
                    instruction,
                    qubits,
                    gib(*bytes),
                    gib(*limit)
                )
            }
            CqamError::CycleLimitExceeded { thread_id, pc, limit } => {
                write!(f, "thread {} reached the cycle limit ({}) at PC {}", thread_id, limit, pc)
            }
            CqamError::ForkError(msg) => {
                write!(f, "Fork error: {}", msg)
            }
            CqamError::SharedMemoryViolation { address, thread_id } => {
                write!(
                    f,
                    "Shared memory violation at address {} from thread {}: writes to .shared only allowed inside HATMS/HATME",
                    address, thread_id
                )
            }
            CqamError::QuantumInAtomicSection { instruction } => {
                write!(
                    f,
                    "Quantum operation {} not allowed inside HATMS/HATME atomic section",
                    instruction
                )
            }
            CqamError::InvalidId { domain, value } => {
                write!(f, "Invalid {} ID: {}", domain, value)
            }
            CqamError::BellPairExhausted { instruction } => {
                write!(f, "Bell pair budget exhausted during {}", instruction)
            }
            CqamError::QpuSubmissionFailed { provider, detail } => {
                write!(f, "QPU submission to {} failed: {}", provider, detail)
            }
            CqamError::QpuDeviceOffline { provider } => {
                write!(f, "QPU device offline: {}", provider)
            }
            CqamError::QpuQubitAllocationFailed { required, available } => {
                write!(
                    f,
                    "QPU qubit allocation failed: need {} qubits, only {} available",
                    required, available
                )
            }
            CqamError::QpuUnsupportedOperation { operation, detail } => {
                write!(f, "QPU unsupported operation {}: {}", operation, detail)
            }
            CqamError::OutcomeUnavailable { instruction, cycle, why } => write!(
                f,
                "{} uses the outcome of the qmeas at cycle {}, which this backend cannot feed \
                 back while the circuit runs (no mid-circuit feedback), nor postselect: {}; the \
                 simulator can",
                instruction, cycle, why
            ),
            CqamError::MonitorUnavailable { instruction, monitor } => write!(
                f,
                "{} reads df, which this backend cannot know: the {} decoherence monitor has \
                 no reading here (a QPU reports no purity; --monitor predicted estimates \
                 decoherence from the device's calibration)",
                instruction, monitor
            ),
            CqamError::QpuShotBudgetExhausted { budget, used } => {
                write!(f, "QPU shot budget exhausted: used {}/{}", used, budget)
            }
            CqamError::QpuCalibrationError { detail } => {
                write!(f, "QPU calibration error: {}", detail)
            }
        }
    }
}

impl std::error::Error for CqamError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            CqamError::IoError(err) => Some(err),
            CqamError::AtLine { error, .. } => Some(error.as_ref()),
            _ => None,
        }
    }
}

impl From<std::io::Error> for CqamError {
    fn from(err: std::io::Error) -> Self {
        CqamError::IoError(err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_qpu_submission_failed_display() {
        let err =
            CqamError::QpuSubmissionFailed { provider: "IBM".into(), detail: "timeout".into() };
        let msg = format!("{}", err);
        assert!(msg.contains("IBM"));
        assert!(msg.contains("timeout"));
    }

    #[test]
    fn test_qpu_device_offline_display() {
        let err = CqamError::QpuDeviceOffline { provider: "IonQ".into() };
        assert!(format!("{}", err).contains("IonQ"));
    }

    #[test]
    fn test_qpu_qubit_allocation_display() {
        let err = CqamError::QpuQubitAllocationFailed { required: 30, available: 27 };
        let msg = format!("{}", err);
        assert!(msg.contains("30") && msg.contains("27"));
    }

    #[test]
    fn test_qpu_unsupported_op_display() {
        let err = CqamError::QpuUnsupportedOperation {
            operation: "QTENSOR".into(),
            detail: "not supported".into(),
        };
        assert!(format!("{}", err).contains("QTENSOR"));
    }

    #[test]
    fn test_qpu_shot_budget_display() {
        let err = CqamError::QpuShotBudgetExhausted { budget: 8192, used: 8192 };
        assert!(format!("{}", err).contains("8192"));
    }

    #[test]
    fn test_qpu_calibration_error_display() {
        let err = CqamError::QpuCalibrationError { detail: "stale data".into() };
        assert!(format!("{}", err).contains("stale"));
    }
}
