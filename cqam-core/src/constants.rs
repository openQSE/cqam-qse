//! Centralized constants for the cqam-core crate.
//!
//! Register file sizes, memory capacities, and other architectural constants
//! that define the CQAM virtual machine's resource limits.

/// Number of integer registers (R0-R15).
pub const INT_REG_COUNT: usize = 16;

/// Number of floating-point registers (F0-F15).
pub const FLOAT_REG_COUNT: usize = 16;

/// Number of complex registers (Z0-Z15).
pub const COMPLEX_REG_COUNT: usize = 16;

/// Number of hybrid registers (H0-H7).
pub const H_REG_COUNT: usize = 8;

/// Number of classical memory cells: 2^20, addressed by 20 bits.
pub const CMEM_SIZE: usize = 1 << 20;

/// Number of quantum memory slots (addressed by u8).
pub const QMEM_SLOTS: usize = 256;
