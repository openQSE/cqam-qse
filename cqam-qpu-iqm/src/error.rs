use std::fmt;

use cqam_core::error::CqamError;

#[derive(Debug)]
pub enum IqmError {
    Configuration(String),
    Api(String),
    InvalidCircuit(String),
    InvalidResult(String),
    Timeout(String),
}

impl fmt::Display for IqmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Configuration(s) => write!(f, "IQM configuration: {s}"),
            Self::Api(s) => write!(f, "IQM API: {s}"),
            Self::InvalidCircuit(s) => write!(f, "IQM circuit: {s}"),
            Self::InvalidResult(s) => write!(f, "IQM result: {s}"),
            Self::Timeout(s) => write!(f, "IQM timeout: {s}"),
        }
    }
}

impl std::error::Error for IqmError {}

impl From<IqmError> for CqamError {
    fn from(value: IqmError) -> Self {
        match value {
            IqmError::InvalidCircuit(detail) => Self::QpuUnsupportedOperation {
                operation: "IQM circuit".into(),
                detail,
            },
            other => Self::QpuSubmissionFailed {
                provider: "IQM".into(),
                detail: other.to_string(),
            },
        }
    }
}
