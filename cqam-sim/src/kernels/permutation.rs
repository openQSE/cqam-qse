//! Permutation kernel (kernel_id = 10).
//!
//! Applies a basis-state permutation |k> -> |sigma(k)> to a quantum register.
//! The permutation table is read from CMEM at dispatch time. Each entry
//! sigma(k) is a plain integer in 0..dim, stored via ISTR/ISTRX.
//!
//! Permutation matrices are structured-sparse unitaries with exactly one entry
//! of 1 in each row and column. Together with DIAGONAL_UNITARY (kernel_id = 9),
//! they form a composable basis for expressing arbitrary unitaries.
//!
//! With a range, the table permutes the basis states of some of the
//! register's qubits, and the others are untouched.

use crate::density_matrix::DensityMatrix;
use crate::kernel::{Kernel, table_shift};
use crate::par;
use crate::statevector::Statevector;
use cqam_core::error::CqamError;
use cqam_core::kernel_spec::check_permutation;

/// Permutation kernel (kernel_id = 10).
///
/// Applies a basis-state permutation: |k> -> |sigma(k)> for all k.
/// The permutation is specified by a table where `table[k] = sigma(k)`.
/// An inverse table is precomputed at construction time to enable
/// cache-friendly parallel gather patterns in `apply_sv` and `apply`.
pub struct Permutation {
    /// The first qubit the table acts on, the most significant of its k
    /// qubits.
    pub first: u8,
    /// The permutation table: `table[k] = sigma(k)`, for the k qubits from
    /// `first`: 2^k entries, k >= 1, every qubit within the register.
    /// Must be a valid permutation: each value in 0..2^k appears exactly once.
    pub table: Vec<usize>,
    /// Precomputed inverse: inverse[sigma(k)] = k.
    /// Enables cache-friendly parallel gather in apply_sv and apply.
    inverse: Vec<usize>,
}

impl Permutation {
    /// Construct a new permutation kernel from a permutation table.
    ///
    /// Validates that the table is a valid permutation (all entries in 0..dim,
    /// each appearing exactly once) and precomputes the inverse permutation.
    ///
    /// # Errors
    ///
    /// Returns `Err` if any entry is out of range or appears more than once.
    pub fn new(table: Vec<usize>) -> Result<Self, CqamError> {
        Self::on_range(0, table)
    }

    /// The kernel for the qubits from `first`, as many as the table has
    /// entries for.
    ///
    /// # Errors
    ///
    /// As [`Permutation::new`].
    pub fn on_range(first: u8, table: Vec<usize>) -> Result<Self, CqamError> {
        check_permutation(INSTR, &table)?;
        let dim = table.len();
        // Build inverse: inverse[sigma(k)] = k
        let mut inverse = vec![0usize; dim];
        for (k, &sigma_k) in table.iter().enumerate() {
            inverse[sigma_k] = k;
        }
        Ok(Self { first, table, inverse })
    }

    /// The inverse permutation of the whole register of `num_qubits`
    /// qubits: the basis state each one comes from.
    fn source(
        &self,
        num_qubits: u8,
    ) -> Result<impl Fn(usize) -> usize + Sync + Send + '_, CqamError> {
        let shift = table_shift(INSTR, self.first, self.table.len(), num_qubits)?;
        let mask = self.table.len() - 1;
        Ok(move |s: usize| s & !(mask << shift) | self.inverse[s >> shift & mask] << shift)
    }
}

const INSTR: &str = "QKERNEL/PERMUTATION";

impl Kernel for Permutation {
    fn apply(&self, input: &DensityMatrix) -> Result<DensityMatrix, CqamError> {
        let dim = input.dimension();
        let inv = self.source(input.num_qubits())?;

        // Gather pattern: result[i][j] = input[inverse[i]][inverse[j]]
        let data = par::map(dim * dim, |x| input.get(inv(x / dim), inv(x % dim)));
        Ok(DensityMatrix::from_raw(input.num_qubits(), data).expect("the input's size"))
    }

    fn supports_statevector(&self) -> bool {
        true
    }

    fn apply_sv(&self, input: &Statevector) -> Result<Statevector, CqamError> {
        let amps = input.amplitudes();
        let inv = self.source(input.num_qubits())?;

        // Gather pattern: new_amps[j] = amps[inverse[j]]
        let new_amps = par::map(input.dimension(), |j| amps[inv(j)]);

        Statevector::from_amplitudes(new_amps)
    }
}
