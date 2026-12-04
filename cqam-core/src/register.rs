//! Register files and hybrid value types for the CQAM virtual machine.
//!
//! Provides fixed-size typed register files for each of the five register
//! namespaces: integer (R), float (F), complex (Z), quantum (Q, in cqam-vm),
//! and hybrid (H). Also defines `HybridValue`, the tagged union stored in the
//! H-file.

use crate::constants::{COMPLEX_REG_COUNT, FLOAT_REG_COUNT, H_REG_COUNT, INT_REG_COUNT};
use crate::error::CqamError;
use crate::instruction::FileSel;
use crate::shot::ShotHistogram;
use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;

/// A register file, as an operand names it: `r0`-`r15`, `f0`-`f15`,
/// `z0`-`z15`, `q0`-`q7` or `h0`-`h7`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RegFile {
    /// Integer registers.
    R,
    /// Float registers.
    F,
    /// Complex registers.
    Z,
    /// Quantum registers.
    Q,
    /// Hybrid registers.
    H,
}

impl RegFile {
    /// The register-name prefix (uppercase).
    pub fn prefix(self) -> char {
        match self {
            RegFile::R => 'R',
            RegFile::F => 'F',
            RegFile::Z => 'Z',
            RegFile::Q => 'Q',
            RegFile::H => 'H',
        }
    }

    /// Number of registers in the file.
    pub fn size(self) -> u8 {
        match self {
            RegFile::R | RegFile::F | RegFile::Z => 16,
            RegFile::Q | RegFile::H => 8,
        }
    }

    /// What an operand of this file looks like, for error messages.
    pub(crate) fn describe(self) -> &'static str {
        match self {
            RegFile::R => "an integer register r0-r15",
            RegFile::F => "a float register f0-f15",
            RegFile::Z => "a complex register z0-z15",
            RegFile::Q => "a quantum register q0-q7",
            RegFile::H => "a hybrid register h0-h7",
        }
    }
}

impl From<FileSel> for RegFile {
    fn from(sel: FileSel) -> Self {
        match sel {
            FileSel::RFile => RegFile::R,
            FileSel::FFile => RegFile::F,
            FileSel::ZFile => RegFile::Z,
        }
    }
}

// =============================================================================
// Integer register file: R0-R15
// =============================================================================

/// 16 general-purpose 64-bit signed integer registers (R0-R15).
///
/// Used by all I-prefix instructions (IADD, ISUB, ILDI, etc.) and as
/// the comparison result target for FEq/FLt/FGt.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct IntRegFile {
    pub regs: [i64; INT_REG_COUNT],
}

impl IntRegFile {
    /// Create a new zero-initialized integer register file.
    pub fn new() -> Self {
        Self::default()
    }

    /// Read integer register `R[idx]`.
    ///
    /// Returns `Err(CqamError::RegisterOutOfBounds)` if `idx >= 16`.
    pub fn get(&self, idx: u8) -> Result<i64, CqamError> {
        if (idx as usize) < self.regs.len() {
            Ok(self.regs[idx as usize])
        } else {
            Err(CqamError::RegisterOutOfBounds { file: RegFile::R, index: idx })
        }
    }

    /// Return the backing array as an immutable slice.
    pub fn as_slice(&self) -> &[i64] {
        &self.regs
    }

    /// Return the backing array as a mutable slice.
    pub fn as_slice_mut(&mut self) -> &mut [i64] {
        &mut self.regs
    }

    /// Write integer register `R[idx]`.
    ///
    /// Returns `Err(CqamError::RegisterOutOfBounds)` if `idx >= 16`.
    pub fn set(&mut self, idx: u8, val: i64) -> Result<(), CqamError> {
        if (idx as usize) < self.regs.len() {
            self.regs[idx as usize] = val;
            Ok(())
        } else {
            Err(CqamError::RegisterOutOfBounds { file: RegFile::R, index: idx })
        }
    }
}

// =============================================================================
// Float register file: F0-F15
// =============================================================================

/// 16 general-purpose 64-bit floating-point registers (F0-F15).
///
/// Used by all F-prefix instructions (FADD, FSUB, FLDI, etc.).
#[derive(Debug, Clone, PartialEq)]
pub struct FloatRegFile {
    pub regs: [f64; FLOAT_REG_COUNT],
}

impl Default for FloatRegFile {
    fn default() -> Self {
        Self { regs: [0.0; FLOAT_REG_COUNT] }
    }
}

impl FloatRegFile {
    /// Create a new zero-initialized float register file.
    pub fn new() -> Self {
        Self::default()
    }

    /// Read float register `F[idx]`.
    ///
    /// Returns `Err(CqamError::RegisterOutOfBounds)` if `idx >= 16`.
    pub fn get(&self, idx: u8) -> Result<f64, CqamError> {
        if (idx as usize) < self.regs.len() {
            Ok(self.regs[idx as usize])
        } else {
            Err(CqamError::RegisterOutOfBounds { file: RegFile::F, index: idx })
        }
    }

    /// Return the backing array as an immutable slice.
    pub fn as_slice(&self) -> &[f64] {
        &self.regs
    }

    /// Return the backing array as a mutable slice.
    pub fn as_slice_mut(&mut self) -> &mut [f64] {
        &mut self.regs
    }

    /// Write float register `F[idx]`.
    ///
    /// Returns `Err(CqamError::RegisterOutOfBounds)` if `idx >= 16`.
    pub fn set(&mut self, idx: u8, val: f64) -> Result<(), CqamError> {
        if (idx as usize) < self.regs.len() {
            self.regs[idx as usize] = val;
            Ok(())
        } else {
            Err(CqamError::RegisterOutOfBounds { file: RegFile::F, index: idx })
        }
    }
}

// =============================================================================
// Complex register file: Z0-Z15
// =============================================================================

/// 16 complex number registers (Z0-Z15), each a pair of f64 (real, imaginary).
///
/// Used by all Z-prefix instructions (ZADD, ZSUB, ZLDI, etc.).
#[derive(Debug, Clone, PartialEq)]
pub struct ComplexRegFile {
    pub regs: [(f64, f64); COMPLEX_REG_COUNT],
}

impl Default for ComplexRegFile {
    fn default() -> Self {
        Self { regs: [(0.0, 0.0); COMPLEX_REG_COUNT] }
    }
}

impl ComplexRegFile {
    /// Create a new zero-initialized complex register file.
    pub fn new() -> Self {
        Self::default()
    }

    /// Read complex register `Z[idx]`.
    ///
    /// Returns `Err(CqamError::RegisterOutOfBounds)` if `idx >= 16`.
    pub fn get(&self, idx: u8) -> Result<(f64, f64), CqamError> {
        if (idx as usize) < self.regs.len() {
            Ok(self.regs[idx as usize])
        } else {
            Err(CqamError::RegisterOutOfBounds { file: RegFile::Z, index: idx })
        }
    }

    /// Return the backing array as an immutable slice.
    pub fn as_slice(&self) -> &[(f64, f64)] {
        &self.regs
    }

    /// Return the backing array as a mutable slice.
    pub fn as_slice_mut(&mut self) -> &mut [(f64, f64)] {
        &mut self.regs
    }

    /// Write complex register `Z[idx]`.
    ///
    /// Returns `Err(CqamError::RegisterOutOfBounds)` if `idx >= 16`.
    pub fn set(&mut self, idx: u8, val: (f64, f64)) -> Result<(), CqamError> {
        if (idx as usize) < self.regs.len() {
            self.regs[idx as usize] = val;
            Ok(())
        } else {
            Err(CqamError::RegisterOutOfBounds { file: RegFile::Z, index: idx })
        }
    }
}

// =============================================================================
// Hybrid value type
// =============================================================================

/// A hybrid value that can hold classical data or a probability distribution
/// resulting from quantum measurement.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum HybridValue {
    /// Uninitialized / empty slot.
    #[default]
    Empty,

    /// Integer value (from reduction or direct write).
    Int(i64),

    /// Float value (from reduction or direct write).
    Float(f64),

    /// Complex value (from reduction).
    Complex(f64, f64),

    /// Probability distribution over basis states.
    /// Each entry is (basis_state: u64, probability: f64).
    /// This is the primary output of QObserve.
    Dist(Vec<(u64, f64)>),

    /// Shot histogram from QPU-realistic sampling.
    Hist(ShotHistogram),

    /// A probability distribution left on the device that computed it
    /// (a GPU). HREDUCE reduces it there; everything else reads it with
    /// [`HybridValue::to_host`], as a [`HybridValue::Dist`].
    DeviceDist(DeviceDist),
}

impl HybridValue {
    /// This value with a device distribution read back into a
    /// [`HybridValue::Dist`]; any other value as it is.
    pub fn to_host(&self) -> Result<Cow<'_, HybridValue>, CqamError> {
        match self {
            HybridValue::DeviceDist(dist) => Ok(Cow::Owned(HybridValue::Dist(dist.0.read()?))),
            other => Ok(Cow::Borrowed(other)),
        }
    }
}

/// A probability distribution over basis states, held where it was
/// computed. Results agree with those of the [`HybridValue::Dist`] that
/// [`read`](DistributionSource::read) returns, to the precision of the
/// device.
pub trait DistributionSource: Send + Sync + fmt::Debug {
    /// The outcomes of probability at least
    /// [`DIST_FLOOR`](crate::quantum_backend::DIST_FLOOR), in order: what a
    /// `Dist` holds.
    fn read(&self) -> Result<Vec<(u64, f64)>, CqamError>;

    /// The mean outcome, sum of k P(k).
    fn mean(&self) -> Result<f64, CqamError>;

    /// The variance about `mean`, sum of (k - mean)^2 P(k).
    fn variance(&self, mean: f64) -> Result<f64, CqamError>;

    /// The most probable outcome; the highest one on ties.
    fn mode(&self) -> Result<u64, CqamError>;

    /// The outcome of a draw `r` in \[0, 1): the first k with r below the
    /// cumulative probability (see [`crate::sampling`]).
    fn sample(&self, r: f64) -> Result<u64, CqamError>;
}

/// A shared handle to a [`DistributionSource`]. Copies share it; two are
/// equal if they are the same distribution.
#[derive(Clone)]
pub struct DeviceDist(pub Arc<dyn DistributionSource>);

impl fmt::Debug for DeviceDist {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "DeviceDist({:?})", self.0)
    }
}

impl PartialEq for DeviceDist {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

// =============================================================================
// Hybrid register file: H0-H7
// =============================================================================

/// 8 hybrid registers (H0-H7), each holding a HybridValue.
///
/// Used by QObserve (writes measurement results) and HReduce (reads for
/// classical reduction).
#[derive(Debug, Clone, PartialEq)]
pub struct HybridRegFile {
    pub regs: [HybridValue; H_REG_COUNT],
}

impl Default for HybridRegFile {
    fn default() -> Self {
        Self { regs: std::array::from_fn(|_| HybridValue::Empty) }
    }
}

impl HybridRegFile {
    /// Create a new hybrid register file with all slots empty.
    pub fn new() -> Self {
        Self::default()
    }

    /// Read hybrid register `H[idx]`.
    ///
    /// Returns `Err(CqamError::RegisterOutOfBounds)` if `idx >= 8`.
    pub fn get(&self, idx: u8) -> Result<&HybridValue, CqamError> {
        if (idx as usize) < self.regs.len() {
            Ok(&self.regs[idx as usize])
        } else {
            Err(CqamError::RegisterOutOfBounds { file: RegFile::H, index: idx })
        }
    }

    /// Return the backing array as an immutable slice.
    pub fn as_slice(&self) -> &[HybridValue] {
        &self.regs
    }

    /// Return the backing array as a mutable slice.
    pub fn as_slice_mut(&mut self) -> &mut [HybridValue] {
        &mut self.regs
    }

    /// Write hybrid register `H[idx]`.
    ///
    /// Returns `Err(CqamError::RegisterOutOfBounds)` if `idx >= 8`.
    pub fn set(&mut self, idx: u8, val: HybridValue) -> Result<(), CqamError> {
        if (idx as usize) < self.regs.len() {
            self.regs[idx as usize] = val;
            Ok(())
        } else {
            Err(CqamError::RegisterOutOfBounds { file: RegFile::H, index: idx })
        }
    }
}
